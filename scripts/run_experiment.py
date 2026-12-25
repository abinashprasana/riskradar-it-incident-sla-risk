"""Run one prefix-based predictive process monitoring experiment.

    python scripts/run_experiment.py --log uci_servicenow
    python scripts/run_experiment.py --log uci_servicenow --learner logreg

The output directory is named after the options, so two different experiments
cannot land in the same place. Re-running an arm replaces it; writing a
different configuration over an existing one needs `--force`.

The recipe comes from `scripts/select_model.py`, which never sees the test
period. Test scores were nevertheless inspected during earlier versions of this
study, so read them as a held-out period, not as a never-opened one.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskradar.encoding import index_encode  # noqa: E402
from riskradar.evaluation import (  # noqa: E402
    case_level_metrics,
    earliness_curve,
    prefix_weighted_auc,
    prefix_weighted_summary,
    reliability_by_k,
)
from riskradar.models import Recipe, train_prefix_length_buckets  # noqa: E402
from riskradar.pipeline import (  # noqa: E402
    DEFAULT_PATHS,
    DEFAULT_SPLIT_MODE,
    DENSE_WINDOW,
    Prepared,
    prepare,
)

SCORED_COLUMNS = ["case_id", "k", "_n_nonterm", "y", "p", "event_ts", "case_end_ts"]


def arm_name(args: argparse.Namespace) -> str:
    """Directory name for a configuration; every non-default option shows up."""
    parts = [args.encoding]
    if args.learner:
        parts.append(args.learner)
    elif args.recipe != "chosen" and args.encoding == "agg":
        parts.append(args.recipe)
    if args.split_mode and args.split_mode != DEFAULT_SPLIT_MODE[args.log]:
        parts.append({"random_case": "randomsplit", "temporal": "temporalsplit"}[args.split_mode])
    if args.seed != 42:
        parts.append(f"seed{args.seed}")
    return "_".join(parts)


def guard_output(out_dir: Path, config: dict, force: bool) -> None:
    """Refuse to replace the results of a different experiment."""
    existing = out_dir / "run_config.json"
    if force or not existing.exists():
        return
    old = json.loads(existing.read_text()).get("config")
    if old != config:
        raise SystemExit(
            f"{out_dir} holds a different experiment:\n  there: {old}\n  now:   {config}\n"
            "Pass --out for a new directory, or --force to replace it."
        )


def load_recipe(args: argparse.Namespace) -> Recipe:
    if args.learner:
        # A control arm: only the learner differs from the original recipe, so
        # it stays comparable with the index-encoding arm.
        return Recipe(learner=args.learner)
    if args.recipe == "original" or args.encoding == "index":
        return Recipe()
    f = ROOT / "artifacts" / args.log / "selection" / "chosen.json"
    if not f.exists():
        raise SystemExit(f"missing {f}; run scripts/select_model.py --log {args.log} first")
    return Recipe.load(f)


def with_times(fold: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Scores with the timestamps later steps need.

    Rounded because a random forest adds its trees up in whatever order threads
    finish, which moves the 16th decimal between otherwise identical runs.
    """
    return fold.assign(p=np.round(p, 8), case_end_ts=fold["_case_end_ts"])[SCORED_COLUMNS]


def still_running_at_boundary(P: Prepared) -> pd.DataFrame:
    """Test-period prefixes of incidents that were already open when it began.

    Training drops these cases. A live queue would still have to score them, and
    Weytjens & De Weerdt (2021, section 5.6) add them back to the test set for
    that reason. They are reported separately rather than mixed in.
    """
    b = P.split.test_boundary
    ci = P.case_index
    running = ci.index[(ci["case_start_ts"] < b) & (ci["case_end_ts"] >= b)]
    px = P.prefix
    return px[px["case_id"].isin(set(running)) & (px["event_ts"] >= b)]


def fit_index_arm(P: Prepared, seed: int) -> tuple[pd.DataFrame, dict]:
    ks = range(1, P.k_max + 1)
    train, test = P.folds["train"], P.folds["test"].copy()
    X = {k: index_encode(train, P.events, k) for k in ks}
    y = {k: train.loc[train["k"] == k, "y"] for k in ks}
    models = train_prefix_length_buckets(X, y, seed=seed)

    test["p"] = np.nan
    for k, pipe in models.items():
        Xk = index_encode(test, P.events, k)
        if not Xk.empty:
            test.loc[test["k"] == k, "p"] = pipe.predict_proba(Xk)[:, 1]
    # A bucket with no model contributes no prediction, so its rows leave the
    # evaluation rather than receiving a fabricated score.
    test = test[test["p"].notna()]
    return with_times(test, test["p"].to_numpy()), {
        "selected_model": "logreg (fixed per bucket)",
        "bucketing": "prefix_length",
        "buckets_fitted": sorted(models),
        "raw_columns_by_bucket": {k: int(X[k].shape[1]) for k in models},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="uci_servicenow", choices=sorted(DEFAULT_PATHS))
    ap.add_argument("--path", default=None)
    ap.add_argument("--encoding", default="agg", choices=["agg", "index"])
    ap.add_argument("--recipe", default="chosen", choices=["chosen", "original"],
                    help="`original` is the recipe used before selection on time splits")
    ap.add_argument("--learner", default=None, choices=["logreg", "random_forest", "xgboost"],
                    help="control arm: the original recipe with this learner")
    ap.add_argument("--split-mode", default=None, choices=["temporal", "random_case"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else ROOT / "artifacts" / args.log / arm_name(args)
    recipe = load_recipe(args)
    config = {
        "log": args.log, "path": args.path, "encoding": args.encoding, "seed": args.seed,
        "split_mode": args.split_mode or DEFAULT_SPLIT_MODE[args.log],
        "recipe": recipe.as_dict() if args.encoding == "agg" else None,
    }
    guard_output(out_dir, config, args.force)

    print(f"[1/4] preparing {args.log} ({config['split_mode']} split)")
    P = prepare(args.log, args.path, args.split_mode, seed=args.seed,
                open_cases=recipe.open_cases, screen=True)
    print(f"      {json.dumps(P.split.as_dict())}")
    for name, f in P.folds.items():
        print(f"      {name}: {len(f):,} prefixes / {f['case_id'].nunique():,} cases "
              f"/ base rate {f['y'].mean():.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    sensitivity = None
    if args.encoding == "agg":
        seeds = tuple(range(args.seed, args.seed + 5))
        print(f"[2/4] fitting {recipe.learner} on train, {len(seeds)} seed(s)")
        pipe = recipe.fit(P.folds["train"], seeds)
        joblib.dump(pipe, out_dir / "model.joblib", compress=3)
        note = {"selected_model": recipe.learner, "bucketing": "single",
                "recipe": recipe.as_dict(), "seeds": list(seeds)}

        print("[3/4] scoring")
        scored = {n: with_times(P.folds[n], recipe.score(pipe, P.folds[n]))
                  for n in ("val", "calib", "test")}
        for n in ("val", "calib"):
            scored[n].to_csv(out_dir / f"scored_{n}.csv", index=False)
        test = scored["test"]
        if P.split_mode == "temporal":
            run = still_running_at_boundary(P)
            both = pd.concat([test, with_times(run, recipe.score(pipe, run))])
            sensitivity = {
                "n_running_cases": int(run["case_id"].nunique()),
                "n_running_prefixes": int(len(run)),
                "prefix_weighted_auc_test_only": prefix_weighted_auc(test["y"], test["p"], test["k"]),
                "prefix_weighted_auc_with_running": prefix_weighted_auc(both["y"], both["p"], both["k"]),
            }
    else:
        print("[2/4] fitting one model per prefix length (index encoding)")
        print("[3/4] scoring")
        test, note = fit_index_arm(P, args.seed)
    test.to_csv(out_dir / "scored_test.csv", index=False)

    print("[4/4] writing artifacts")
    curves = pd.concat(
        [earliness_curve(test, cohort=c, k_max=P.k_max) for c in ("variable", "fixed")],
        ignore_index=True,
    )
    ev = P.events.attrs
    summary = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "log": args.log,
        "encoding": args.encoding,
        **note,
        "k_max": P.k_max,
        "n_cases_total": P.n_cases_total,
        "n_cases_dense_window": len(P.case_index),
        "n_prefixes_total": len(P.prefix),
        "n_cases_dropped_all_terminal": ev.get("n_cases_dropped_all_terminal", 0),
        "breach_rate_dropped_cases": ev.get("breach_rate_dropped"),
        "breach_rate_kept_cases": ev.get("breach_rate_kept"),
        "split_mode": P.split_mode,
        "split": P.split.as_dict(),
        "label_construction": {**P.labels.attrs, "kind": P.spec.label_kind},
        "start_date_auc_by_fold": P.meta["start_date_auc"],
        "prefixes_past_deadline": P.meta["share_past_deadline"],
        "base_rate_by_fold": {n: float(f["y"].mean()) for n, f in P.folds.items()},
        "breach_rate_by_fold_cases": {
            n: float(f.drop_duplicates("case_id")["y"].mean()) for n, f in P.folds.items()
        },
        "test_variable_cohort": prefix_weighted_summary(curves[curves["cohort"] == "variable"]),
        "test_fixed_cohort": prefix_weighted_summary(curves[curves["cohort"] == "fixed"]),
        "test_case_level_at_k1": case_level_metrics(test, at_k=1),
        "including_cases_running_at_boundary": sensitivity,
    }
    curves.to_csv(out_dir / "per_k.csv", index=False)
    reliability_by_k(test).to_csv(out_dir / "reliability_by_k.csv", index=False)
    P.meta["leakage_report"].to_csv(out_dir / "leakage_report.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    (out_dir / "run_config.json").write_text(json.dumps({
        "config": config,
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "n_sentinel_events_dropped": ev.get("n_sentinel_events_dropped"),
        "dense_window": DENSE_WINDOW.get(args.log),
    }, indent=2))

    print(curves[["cohort", "k", "n_k", "base_rate_k", "auc", "auc_lo", "auc_hi", "ece"]]
          .round(4).to_string(index=False))
    print(f"\nartifacts -> {out_dir}")


if __name__ == "__main__":
    main()
