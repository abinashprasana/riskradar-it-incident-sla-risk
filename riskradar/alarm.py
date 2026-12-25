"""Cost-sensitive alarms: when to escalate, given what escalation costs.

An AUC does not tell a team lead what to do. A threshold does, but only once
someone says what a false alarm costs relative to a missed breach. This turns
the probability into a decision under an explicit, stated cost model, following
the alarm-based framing of Fahrenkrog-Petersen, Tax, Teinemaa, Dumas, de Leoni,
Maggi & Weidlich, "Fire Now, Fire Later", Knowledge and Information Systems
64(2), 559-587, 2022.

The alarm fires **once per case** and monitoring then stops. A per-prefix
threshold would let one incident raise eight alarms, which is not how a queue
works.

    never fires, no breach   0
    never fires, breach      c_breach
    fires, no breach         c_intervene
    fires, breach            c_intervene + (1 - effectiveness) * c_breach

`effectiveness` is the share of breaches an early escalation actually averts.
It is a stated assumption, not a measured quantity -- this log records no
interventions, so nothing here can estimate it. The sweep exists precisely
because that number is unknown.

Two extensions from the same paper are available through `Policy`: a different
threshold for early and late prefixes, and a firing delay that waits for several
consecutive scores over the threshold before trusting them.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

# Both trivial policies are inside the search. Without NEVER, a tuner told that
# escalating costs more than it saves still has to pick some threshold that
# fires, and its loss says nothing about the model.
ALWAYS = 0.0
NEVER = 1.01
TAU_GRID = np.concatenate([[ALWAYS], np.arange(0.02, 1.0, 0.02).round(2), [NEVER]])


@dataclass(frozen=True)
class CostModel:
    c_intervene: float = 1.0
    c_breach: float = 10.0
    effectiveness: float = 0.5

    @property
    def ratio(self) -> float:
        return self.c_intervene / self.c_breach

    def break_even_threshold(self) -> float:
        """Closed-form p* for a single decision: (c_i / c_b) / effectiveness.

        Escalating is worth it when c_i + (1-e)*c_b*p < c_b*p. This ignores the
        sequential structure -- the real alarm may wait for a later, better
        informed prefix -- so it is a sanity anchor for the grid search rather
        than a replacement for it.
        """
        if self.effectiveness <= 0:
            return float("inf")
        return self.ratio / self.effectiveness

    def per_case(self, fired: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.where(
            fired,
            self.c_intervene + np.where(y, (1 - self.effectiveness) * self.c_breach, 0.0),
            np.where(y, self.c_breach, 0.0),
        )


@dataclass(frozen=True)
class Policy:
    """Fire when `delay` consecutive scores reach the threshold for their k."""

    tau: float
    tau_late: float | None = None
    late_from: int | None = None
    delay: int = 1

    def thresholds(self, k_max: int) -> np.ndarray:
        t = np.full(k_max, self.tau, dtype=float)
        if self.tau_late is not None:
            t[self.late_from - 1 :] = self.tau_late
        return t


@dataclass(frozen=True)
class ScoreTable:
    """Scores as cases x k, NaN where a case never reached that length."""

    p: np.ndarray
    y: np.ndarray
    case_ids: np.ndarray

    @classmethod
    def build(cls, scored: pd.DataFrame) -> "ScoreTable":
        k_max = int(scored["k"].max())
        wide = scored.pivot(index="case_id", columns="k", values="p")
        wide = wide.reindex(columns=range(1, k_max + 1))
        y = scored.groupby("case_id")["y"].first().reindex(wide.index)
        return cls(wide.to_numpy(dtype=float), y.to_numpy().astype(bool), wide.index.to_numpy())

    def fired_at(self, policy: Policy) -> np.ndarray:
        """k at which each case's alarm fires, 0 if it never does."""
        with np.errstate(invalid="ignore"):
            over = self.p >= policy.thresholds(self.p.shape[1])
        run = over
        for lag in range(1, policy.delay):
            shifted = np.zeros_like(over)
            shifted[:, lag:] = over[:, :-lag]
            run = run & shifted
        return np.where(run.any(axis=1), run.argmax(axis=1) + 1, 0)


def _table(scored: pd.DataFrame | ScoreTable) -> ScoreTable:
    return scored if isinstance(scored, ScoreTable) else ScoreTable.build(scored)


def _policy(rule: float | Policy) -> Policy:
    return rule if isinstance(rule, Policy) else Policy(float(rule))


def first_alarm(scored: pd.DataFrame | ScoreTable, rule: float | Policy) -> pd.DataFrame:
    """One row per case: whether an alarm fired, and at which prefix."""
    t = _table(scored)
    k = t.fired_at(_policy(rule))
    return pd.DataFrame(
        {"y": t.y.astype(int), "fired_k": np.where(k > 0, k, np.nan), "fired": k > 0},
        index=pd.Index(t.case_ids, name="case_id"),
    )


def evaluate_alarm(
    scored: pd.DataFrame | ScoreTable, rule: float | Policy, cost: CostModel
) -> dict:
    t, policy = _table(scored), _policy(rule)
    k = t.fired_at(policy)
    fired, y = k > 0, t.y
    return {
        "threshold": policy.tau,
        "n_cases": int(len(y)),
        "alarm_rate": float(fired.mean()),
        "mean_cost": float(cost.per_case(fired, y).mean()),
        "mean_alarm_k": float(k[fired].mean()) if fired.any() else float("nan"),
        "recall": float(fired[y].mean()) if y.any() else float("nan"),
        "precision": float(y[fired].mean()) if fired.any() else float("nan"),
    }


def baselines(scored: pd.DataFrame | ScoreTable, cost: CostModel) -> dict:
    """The two trivial policies any threshold must beat to be worth having."""
    prevalence = float(_table(scored).y.mean())
    return {
        "never_alarm": prevalence * cost.c_breach,
        "always_alarm_at_k1": cost.c_intervene
        + (1 - cost.effectiveness) * cost.c_breach * prevalence,
        "prevalence": prevalence,
    }


def flexible_policies(k_max: int) -> list[Policy]:
    """Early/late thresholds crossed with a firing delay, plus every plain one."""
    coarse = np.concatenate([[ALWAYS], np.arange(0.05, 1.0, 0.05).round(2), [NEVER]])
    plain = [Policy(float(t), delay=d) for t, d in product(TAU_GRID, (1, 2, 3))]
    split = [
        Policy(float(a), float(b), s, d)
        for s, d in product(range(2, min(k_max, 6) + 1), (1, 2, 3))
        for a, b in product(coarse, coarse)
        if a != b
    ]
    return plain + split


class Tuner:
    """Finds the cheapest policy on a tuning fold, for any cost model.

    Which cases a policy fires on does not depend on costs, so each policy is
    applied once and every cost cell is then a dot product.
    """

    def __init__(self, scored: pd.DataFrame | ScoreTable, policies: list[Policy]):
        t = _table(scored)
        self.policies = policies
        fired = np.array([t.fired_at(p) > 0 for p in policies])
        n = len(t.y)
        self.hit = (fired & t.y).sum(axis=1) / n
        self.false = (fired & ~t.y).sum(axis=1) / n
        self.miss = (~fired & t.y).sum(axis=1) / n

    def costs(self, cost: CostModel) -> np.ndarray:
        return (
            (self.hit + self.false) * cost.c_intervene
            + self.hit * (1 - cost.effectiveness) * cost.c_breach
            + self.miss * cost.c_breach
        )

    def best(self, cost: CostModel) -> Policy:
        return self.policies[int(np.argmin(self.costs(cost).round(12)))]


def optimise_threshold(
    scored: pd.DataFrame | ScoreTable,
    cost: CostModel,
    grid: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame]:
    """Grid-search the single firing threshold that minimises cost per case.

    Must be run on the validation fold. Choosing it on test would make the
    reported saving a best-of-N, which is the error this project exists to
    avoid repeating.
    """
    grid = TAU_GRID if grid is None else grid
    t = _table(scored)
    df = pd.DataFrame([evaluate_alarm(t, x, cost) for x in grid])
    return float(df.loc[df["mean_cost"].idxmin(), "threshold"]), df


def saving_interval(
    scored: pd.DataFrame | ScoreTable,
    rule: float | Policy,
    cost: CostModel,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Saving against the better trivial policy, with a 95% case bootstrap.

    The better trivial policy is re-chosen inside each resample. Fixing it in
    advance would understate how strong the alternative is.
    """
    t = _table(scored)
    mine = cost.per_case(t.fired_at(_policy(rule)) > 0, t.y)
    never = cost.per_case(np.zeros(len(t.y), dtype=bool), t.y)
    always = cost.per_case(np.ones(len(t.y), dtype=bool), t.y)

    def saving(rows) -> float:
        base = min(never[rows].mean(), always[rows].mean())
        return 1 - mine[rows].mean() / base if base > 0 else float("nan")

    rng = np.random.default_rng(seed)
    n = len(t.y)
    boots = [saving(rng.integers(0, n, n)) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(saving(slice(None))), float(lo), float(hi)


def decision_value_by_k(
    scored_val: pd.DataFrame,
    scored_test: pd.DataFrame,
    cost: CostModel,
    n_boot: int = 1000,
) -> pd.DataFrame:
    """What the model is worth if the escalate/leave decision is made at k.

    For every prefix length: tune one threshold on validation cases that reached
    k, apply it to test cases that reached k, and compare with the better of
    escalating all of them or none. This is what "how early can you act on it"
    means once it has to be computed rather than read off a curve.
    """
    rows = []
    for k in sorted(scored_test["k"].unique()):
        v = scored_val[scored_val["k"] == k].assign(k=1)
        t = scored_test[scored_test["k"] == k].assign(k=1)
        tau, _ = optimise_threshold(v, cost)
        saving, lo, hi = saving_interval(t, tau, cost, n_boot=n_boot)
        rows.append({"k": int(k), "n": len(t), "breach_rate": float(t["y"].mean()),
                     "tau": tau, "saving": saving, "saving_lo": lo, "saving_hi": hi})
    return pd.DataFrame(rows)


def earliest_actionable_k(by_k: pd.DataFrame) -> int | None:
    """First k from which the saving is above zero with 95% confidence."""
    ok = by_k.loc[by_k["saving_lo"] > 0, "k"]
    return int(ok.min()) if len(ok) else None


def sweep(
    scored_val: pd.DataFrame,
    scored_test: pd.DataFrame,
    ratios=(0.02, 0.05, 0.10, 0.20, 0.50, 1.00),
    effectivenesses=(0.2, 0.5, 0.8, 1.0),
    n_boot: int = 1000,
) -> pd.DataFrame:
    """Tune on val and apply to test, across the cost assumptions.

    The point of the grid is honesty about what is assumed. If the recommended
    threshold swings wildly across plausible cost ratios, the decision layer is
    driven by the assumption rather than by the model, and that should be
    visible rather than hidden behind one chosen operating point.
    """
    val, test = ScoreTable.build(scored_val), ScoreTable.build(scored_test)
    plain = Tuner(val, [Policy(float(t)) for t in TAU_GRID])
    flexible = Tuner(val, flexible_policies(val.p.shape[1]))

    rows = []
    for r, e in product(ratios, effectivenesses):
        cost = CostModel(c_intervene=r * 10.0, c_breach=10.0, effectiveness=e)
        policy = plain.best(cost)
        at_test = evaluate_alarm(test, policy, cost)
        base = baselines(test, cost)
        saving, lo, hi = saving_interval(test, policy, cost, n_boot)
        flex = flexible.best(cost)
        f_saving, f_lo, f_hi = saving_interval(test, flex, cost, n_boot)
        half, _, _ = saving_interval(test, 0.5, cost, n_boot=1)
        rows.append({
            "cost_ratio": r,
            "effectiveness": e,
            "tau_star": policy.tau,
            "break_even_p": cost.break_even_threshold(),
            "test_mean_cost": at_test["mean_cost"],
            "best_trivial_cost": min(base["never_alarm"], base["always_alarm_at_k1"]),
            "saving_vs_trivial": saving,
            "saving_lo": lo,
            "saving_hi": hi,
            "saving_at_half": half,
            "alarm_rate": at_test["alarm_rate"],
            "mean_alarm_k": at_test["mean_alarm_k"],
            "recall": at_test["recall"],
            "precision": at_test["precision"],
            "flex_tau": flex.tau,
            "flex_tau_late": flex.tau_late,
            "flex_late_from": flex.late_from,
            "flex_delay": flex.delay,
            "flex_saving": f_saving,
            "flex_saving_lo": f_lo,
            "flex_saving_hi": f_hi,
        })
    return pd.DataFrame(rows)
