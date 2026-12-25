"""Conformal coverage, three ways, plus one that cannot be deployed.

    python scripts/run_conformal.py --log uci_servicenow

    standard           one threshold per prefix-length bin
    label_conditional  one per bin and class; valid if only the breach rate moved
    adaptive           standard, then adjusted as incidents close

Comparing them says what kind of drift this is. Coverage is reported over rows;
averaging the per-k figures would give 478 rows at k=8 the weight of 5,707 at
k=1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskradar.conformal import (  # noqa: E402
    adaptive_sets,
    calibrate,
    coverage_report,
    predict_sets,
)

LEVELS = (0.20, 0.10, 0.05)


def overall(sets: np.ndarray, y: np.ndarray) -> dict:
    hit = sets[np.arange(len(y)), y]
    return {
        "coverage": float(hit.mean()),
        "coverage_breach": float(hit[y == 1].mean()),
        "coverage_no_breach": float(hit[y == 0].mean()),
        "mean_set_size": float(sets.sum(axis=1).mean()),
        "decided_rate": float((sets.sum(axis=1) == 1).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="uci_servicenow")
    ap.add_argument("--arm", default="agg")
    args = ap.parse_args()

    run = ROOT / "artifacts" / args.log / args.arm
    calib = pd.read_csv(run / "scored_calib.csv")
    test = pd.read_csv(run / "scored_test.csv")
    y, k = test["y"].to_numpy(int), test["k"].to_numpy()

    print(f"conformal coverage for {args.log}/{args.arm}: calib {len(calib):,}, test {len(test):,}")
    rows, summary = [], {}
    for eps in LEVELS:
        plain, label = (
            calibrate(calib["p"], calib["y"], calib["k"], epsilon=eps, by_label=b)
            for b in (False, True)
        )
        methods = {
            "standard": predict_sets(test["p"], k, plain),
            "label_conditional": predict_sets(test["p"], k, label),
            "adaptive": adaptive_sets(test, calib, epsilon=eps),
            # Impossible in practice. It isolates what waiting for closure costs.
            "adaptive_no_delay": adaptive_sets(
                test.assign(case_end_ts=test["event_ts"]), calib, epsilon=eps
            ),
        }
        summary[f"eps={eps}"] = {"nominal_coverage": 1 - eps, "n_by_bin": plain.as_dict()["n_by_bin"]}
        for name, sets in methods.items():
            rep = coverage_report(sets, y, k, plain)
            rep.insert(0, "epsilon", eps)
            rep.insert(0, "method", name)
            rows.append(rep)
            o = overall(sets, y)
            summary[f"eps={eps}"][name] = o
            print(f"  nominal {1 - eps:.0%}  {name:18s} covered {o['coverage']:.3f} "
                  f"(breach {o['coverage_breach']:.3f}, met {o['coverage_no_breach']:.3f})  "
                  f"set size {o['mean_set_size']:.2f}  single answer {o['decided_rate']:.0%}")

    pd.concat(rows, ignore_index=True).to_csv(run / "conformal.csv", index=False)
    (run / "conformal_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"artifacts -> {run}")


if __name__ == "__main__":
    main()
