"""Choose the headline recipe without looking at the test period.

    python scripts/select_model.py --log uci_servicenow --tune 40

Every candidate is trained and scored on three earlier time splits that lie
entirely inside the training and validation folds, so the choice faces the same kind of drift
the test period will bring. Seeds are averaged.

The adoption rule was fixed before the run: beat the current recipe on average
across splits, and lose no more than 0.005 on any of them. Writes every
candidate, including the rejected ones, to `artifacts/<log>/selection/`.

BPI 2013 has no usable time split (72% of its modelling pool straddles the
boundary), so it selects on its random validation fold instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import TargetEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskradar.encoding import aggregation_encode, build_preprocess_pipeline  # noqa: E402
from riskradar.evaluation import prefix_weighted_auc  # noqa: E402
from riskradar.models import Recipe  # noqa: E402
from riskradar.pipeline import prepare  # noqa: E402
from riskradar.splitting import rolling_origin_folds  # noqa: E402

BOUNDARIES = ("2016-04-04", "2016-04-11", "2016-04-18")
MAX_LOSS = 0.005
SEEDS = (42, 43, 44)
RECENCY_HALF_LIFE_DAYS = 14
HIGH_CARDINALITY = (
    "static__caller_id", "static__opened_by", "static__sys_created_by", "static__location",
    "static__subcategory", "static__u_symptom", "static__category", "dyn_cat__resource",
    "static__product", "dyn_cat__owner_first_name",
)


def sample_params(rng: np.random.Generator) -> dict:
    """One random XGBoost configuration. Order matters: it fixes the sequence."""
    return {
        "max_depth": int(rng.integers(3, 9)),
        "learning_rate": float(10 ** rng.uniform(-2, np.log10(0.2))),
        "n_estimators": int(rng.integers(150, 801)),
        "min_child_weight": int(rng.integers(1, 21)),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "colsample_bytree": float(rng.uniform(0.6, 1.0)),
        "reg_lambda": float(10 ** rng.uniform(-1, 1.5)),
    }


class Fold:
    """One split, with the expensive one-hot step done once per column set."""

    def __init__(self, train: pd.DataFrame, val: pd.DataFrame):
        self.train, self.val = train, val
        self._cache: dict = {}
        self._members: dict = {}

    def matrices(self, recipe: Recipe, target_encode: bool = False):
        key = (recipe.open_cases, recipe.arrivals, target_encode)
        if key not in self._cache:
            X, V = (recipe.columns(aggregation_encode(f)) for f in (self.train, self.val))
            pre = build_preprocess_pipeline(X)
            if target_encode:
                hi = [c for c in HIGH_CARDINALITY if c in X]
                X[hi], V[hi] = X[hi].fillna("__MISSING__"), V[hi].fillna("__MISSING__")
                kept = [(n, p, [c for c in cols if c not in hi]) for n, p, cols in pre.transformers]
                enc = TargetEncoder(target_type="binary", random_state=42)
                pre = ColumnTransformer([*kept, ("target", enc, hi)])
            # fit_transform, so TargetEncoder cross-fits on the training rows.
            Xt = pre.fit_transform(X, self.train["y"])
            self._cache[key] = Xt, pre.transform(V)
        return self._cache[key]

    def score(self, recipe: Recipe, extra: str = "") -> float:
        """Validation AUC. An averaged recipe reuses members already fitted."""
        z = []
        for name in recipe.learner.split("+"):
            # `params` only reaches XGBoost, so other members do not depend on it.
            member = replace(recipe, learner=name, params=recipe.params if name == "xgboost" else ())
            key = (member, extra)
            if key not in self._members:
                self._members[key] = self._fit_member(member, extra)
            z.append(self._members[key])
        v = self.val
        return prefix_weighted_auc(v["y"], np.mean(z, axis=0), v["k"])

    def _fit_member(self, recipe: Recipe, extra: str) -> np.ndarray:
        """Log-odds on the validation rows, as `models.MeanLogOdds` averages them."""
        X, V = self.matrices(recipe, extra == "target_encoding")
        w = recipe.weights(self.train)
        if extra == "recency":
            start = self.train["_case_start_ts"]
            age = (start.max() - start).dt.total_seconds().to_numpy() / 86400
            w = (1.0 if w is None else w) * 0.5 ** (age / RECENCY_HALF_LIFE_DAYS)
        y = self.train["y"]
        clf = recipe.classifier(y, w, SEEDS).fit(X, y, sample_weight=w)
        p = np.clip(clf.predict_proba(V)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="uci_servicenow", choices=["uci_servicenow", "bpi2013"])
    ap.add_argument("--tune", type=int, default=0, metavar="N")
    args = ap.parse_args()

    P = prepare(args.log, open_cases=True)
    # calib stays out: its conformal guarantee needs data no choice has touched.
    pool = P.split.train.union(P.split.val)
    if P.split_mode == "temporal":
        pairs = rolling_origin_folds(P.case_index.loc[pool], BOUNDARIES)
    else:
        pairs = [(P.split.train, P.split.val)]
    folds = []
    for tr, va in pairs:
        f = Fold(*(P.prefix[P.prefix["case_id"].isin(set(ix))] for ix in (tr, va)))
        folds.append(f)
        print(f"train {len(tr):,} cases (prefix breach {f.train['y'].mean():.3f}), "
              f"validate {len(va):,} ({f.val['y'].mean():.3f})")

    base = Recipe()
    candidates: list[tuple[str, Recipe, str]] = [("current", base, "")]
    for cw, iw, oc, ar in product((True, False), (False, True), (False, True), (True, False)):
        r = Recipe(class_weight=cw, case_weight=iw, open_cases=oc, arrivals=ar)
        if r != base:
            name = "+".join(n for n, on in (("no_class_weight", not cw), ("case_weight", iw),
                                            ("open_cases", oc), ("no_arrivals", not ar)) if on)
            candidates.append((name, r, ""))
    candidates += [
        ("recency", base, "recency"),
        ("target_encoding", base, "target_encoding"),
        ("logreg", replace(base, learner="logreg"), ""),
        ("random_forest", replace(base, learner="random_forest"), ""),
        ("xgboost_logreg", replace(base, learner="xgboost+logreg"), ""),
        ("xgboost_logreg+case_weight",
         replace(base, learner="xgboost+logreg", case_weight=True), ""),
        ("xgboost_logreg_forest", replace(base, learner="xgboost+logreg+random_forest"), ""),
    ]

    rows = []

    def trial(name, recipe, extra=""):
        t0 = time.time()
        s = [f.score(recipe, extra) for f in folds]
        ref = rows[0]["scores"] if rows else s
        gain = np.subtract(s, ref)
        rows.append({
            "candidate": name, "scores": s, "mean": float(np.mean(s)),
            "mean_gain": float(gain.mean()), "worst_change": float(gain.min()),
            "adoptable": bool(gain.mean() > 0 and gain.min() >= -MAX_LOSS),
            "recipe": recipe, "extra": extra,
        })
        print(f"  {name:42s} {np.round(s, 4)} gain {gain.mean():+.4f} "
              f"worst {gain.min():+.4f} ({time.time() - t0:.0f}s)", flush=True)

    def best():
        # An `extra` is not part of a Recipe, so it can win only by being built.
        ok = [r for r in rows if r["adoptable"] and not r["extra"]]
        return max(ok, key=lambda r: r["mean"], default=rows[0])

    for c in candidates:
        trial(*c)
    winner = best()
    print(f"structure: {winner['candidate']}")

    if args.tune and "xgboost" in winner["recipe"].learner:
        rng = np.random.default_rng(42)
        for i in range(args.tune):
            tuned = replace(winner["recipe"], params=tuple(sorted(sample_params(rng).items())))
            trial(f"tuned_{i:02d}", tuned)
        winner = best()
    print(f"chosen: {winner['candidate']}  mean gain {winner['mean_gain']:+.4f}")

    out = ROOT / "artifacts" / args.log / "selection"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{**{k: v for k, v in r.items() if k not in ("scores", "recipe", "extra")},
          **{f"split_{i + 1}": s for i, s in enumerate(r["scores"])},
          "params": json.dumps(dict(r["recipe"].params))} for r in rows]
    ).to_csv(out / "candidates.csv", index=False)
    (out / "chosen.json").write_text(json.dumps({
        "chosen": winner["candidate"],
        "recipe": winner["recipe"].as_dict(),
        "mean_gain": winner["mean_gain"],
        "rule": f"mean gain > 0 and no split worse than -{MAX_LOSS}",
        "boundaries": list(BOUNDARIES) if P.split_mode == "temporal" else None,
        "seeds": list(SEEDS),
        "n_candidates": len(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
