"""Split conformal prediction, conditioned on prefix length.

Turns a score into a *set* of labels that contains the truth with a stated
frequency. A singleton {breach} is a confident call; {breach, no-breach} means
the model declines to commit at that confidence level. That is what closes the
loop on the project's own question -- the earliness curve says accuracy rises
with k, and this says at which k a decision meets a stated reliability bar.

Two design points that are specific to this data rather than to conformal
prediction in general:

**Binning.** Coverage should hold at each prefix length, not merely on average,
so the calibration is Mondrian-conditioned on k. The calibration fold is thin at
the long end, so k in {6, 7, 8} is pooled into one bin, which is defensible
because the base rate is nearly flat across those three lengths.

`by_label=True` conditions on the class as well. It costs larger sets, and buys
validity under label shift without estimating anything: if only P(y) moves, each
class's scores are still exchangeable with that class's calibration scores
(Podkopaev & Ramdas, UAI 2021, section 2.2). So it is also a test. Where the
label-conditional sets still under-cover, P(x|y) moved too and no reweighting of
the breach rate could have fixed it.

**Validity.** Split conformal guarantees marginal coverage under
exchangeability. A deliberately temporal split breaks exchangeability, and this
log drifts hard (train prior 0.56 against test 0.40). Under-coverage is
therefore an expected *measurement* of that drift, not a bug in the method, and
it is reported rather than explained away. `adaptive_sets` is the version that
responds to it, by learning from cases as they close.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Prefix lengths sharing a calibration bin, because individually they are too
# small to estimate a quantile from. See module docstring.
DEFAULT_POOL = (6, 7, 8)


def bin_of(k: np.ndarray, pool: tuple[int, ...] = DEFAULT_POOL) -> np.ndarray:
    """Map prefix length to Mondrian bin id; pooled lengths share the lowest id."""
    k = np.asarray(k)
    if not pool:
        return k.astype(int)
    lo = min(pool)
    return np.where(np.isin(k, pool), lo, k).astype(int)


@dataclass
class ConformalCalibration:
    """Per-bin nonconformity quantiles at a fixed miscoverage level."""

    epsilon: float
    quantiles: dict[int, float] = field(default_factory=dict)
    n_per_bin: dict[int, int] = field(default_factory=dict)
    pool: tuple[int, ...] = DEFAULT_POOL
    by_label: bool = False

    def key(self, b: int, label: int) -> int:
        """Bin id, or bin and class packed into one id when label-conditional."""
        return int(b) * 10 + label if self.by_label else int(b)

    def as_dict(self) -> dict:
        return {
            "epsilon": self.epsilon,
            "nominal_coverage": 1 - self.epsilon,
            "pooled_bins": list(self.pool),
            "quantile_by_bin": {str(k): round(v, 5) for k, v in sorted(self.quantiles.items())},
            "n_by_bin": {str(k): v for k, v in sorted(self.n_per_bin.items())},
        }


def _nonconformity(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1 - p(true label). Large means the model was confidently wrong."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    y = np.asarray(y)
    return np.where(y == 1, 1.0 - p, p)


def calibrate(
    p: np.ndarray,
    y: np.ndarray,
    k: np.ndarray,
    epsilon: float = 0.1,
    pool: tuple[int, ...] = DEFAULT_POOL,
    by_label: bool = False,
) -> ConformalCalibration:
    """Per-bin conformal quantile at the ceil((n+1)(1-eps)) order statistic.

    The finite-sample correction (n+1 rather than n) is what makes the coverage
    guarantee exact rather than asymptotic, and it matters at these fold sizes.
    """
    alpha = _nonconformity(p, y)
    bins = bin_of(k, pool)
    cal = ConformalCalibration(epsilon=epsilon, pool=pool, by_label=by_label)
    if by_label:
        bins = bins * 10 + np.asarray(y).astype(int)

    for b in np.unique(bins):
        a = np.sort(alpha[bins == b])
        n = len(a)
        rank = int(np.ceil((n + 1) * (1 - epsilon))) - 1
        # Too few points to reach the requested quantile. The guarantee then
        # needs an infinite threshold, i.e. admit the label; nonconformity never
        # exceeds 1, so 1.0 does that. The largest observed score would not.
        cal.quantiles[int(b)] = float(a[rank]) if rank < n else 1.0
        cal.n_per_bin[int(b)] = int(n)
    return cal


def predict_sets(p: np.ndarray, k: np.ndarray, cal: ConformalCalibration) -> np.ndarray:
    """(n, 2) boolean array: does the set contain label 0, label 1?

    A label is admitted when its nonconformity does not exceed the bin's
    threshold, so both, one, or neither may be present. The empty set is not an
    error -- it means the model is confidently wrong about both options at this
    level, which is itself informative.
    """
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    bins = bin_of(k, cal.pool)
    q0, q1 = (
        np.array([cal.quantiles.get(cal.key(b, label), 1.0) for b in bins]) for label in (0, 1)
    )
    return np.stack([(p <= q0), ((1.0 - p) <= q1)], axis=1)


def adaptive_sets(
    test: pd.DataFrame,
    calib: pd.DataFrame,
    epsilon: float = 0.1,
    gamma: float = 0.005,
    pool: tuple[int, ...] = DEFAULT_POOL,
) -> np.ndarray:
    """Adaptive conformal inference with outcomes that arrive late.

    Gibbs & Candes (NeurIPS 2021): after each outcome, nudge the working level
    by gamma * (epsilon - missed), so a run of misses widens later sets. gamma is
    their recommended 0.005, not tuned here.

    An incident's outcome is unknown until it closes, so the update for a
    prediction is applied at `case_end_ts`, never earlier. That delay is the
    honest cost of using this on a live queue. `test` needs k, y, p, event_ts and
    case_end_ts; `calib` needs k, y, p. Sets come back in the order of `test`.
    """
    scores = _nonconformity(calib["p"], calib["y"])
    cal_bins = bin_of(calib["k"], pool)
    sorted_scores = {int(b): np.sort(scores[cal_bins == b]) for b in np.unique(cal_bins)}

    p, y = test["p"].to_numpy(dtype=float), test["y"].to_numpy(dtype=int)
    bins = bin_of(test["k"].to_numpy(), pool)
    seen = pd.to_datetime(test["event_ts"]).to_numpy()
    closes = pd.to_datetime(test["case_end_ts"]).to_numpy()

    sets = np.zeros((len(test), 2), dtype=bool)
    level = epsilon
    pending: list[tuple] = []
    for i in np.argsort(seen, kind="stable"):
        while pending and pending[0][0] < seen[i]:
            level += gamma * (epsilon - heapq.heappop(pending)[2])
        a = sorted_scores.get(int(bins[i]), np.empty(0))
        rank = int(np.ceil((len(a) + 1) * (1 - level))) - 1
        q = -1.0 if rank < 0 else (a[rank] if rank < len(a) else 1.0)
        sets[i] = (p[i] <= q, 1.0 - p[i] <= q)
        heapq.heappush(pending, (closes[i], int(i), int(not sets[i, y[i]])))
    return sets


def coverage_report(
    sets: np.ndarray,
    y: np.ndarray,
    k: np.ndarray,
    cal: ConformalCalibration,
) -> pd.DataFrame:
    """Empirical coverage and set size per prefix length.

    `covered` is the number that matters: the share of rows whose set contains
    the true label. It should sit near 1 - epsilon, and where it does not, the
    exchangeability assumption is what failed.
    """
    y = np.asarray(y).astype(int)
    contains = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)

    df = pd.DataFrame({"k": np.asarray(k), "covered": contains, "size": size, "y": y})
    out = (
        df.groupby("k")
        .agg(
            n=("covered", "size"),
            coverage=("covered", "mean"),
            mean_set_size=("size", "mean"),
            singleton_rate=("size", lambda s: float((s == 1).mean())),
            abstain_rate=("size", lambda s: float((s == 2).mean())),
            empty_rate=("size", lambda s: float((s == 0).mean())),
        )
        .reset_index()
    )
    out["nominal"] = 1 - cal.epsilon
    out["gap"] = out["coverage"] - out["nominal"]
    out["bin"] = bin_of(out["k"].to_numpy(), cal.pool)
    return out
