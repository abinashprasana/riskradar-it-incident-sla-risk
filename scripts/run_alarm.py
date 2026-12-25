"""Cost-sensitive alarms, and how early acting on the score pays.

    python scripts/run_alarm.py --log uci_servicenow

Policies are tuned on the validation fold and applied unchanged to test, across
a grid of cost assumptions. Writes `alarm_sweep.csv`, `decision_by_k.csv` and
`alarm_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskradar.alarm import (  # noqa: E402
    CostModel,
    baselines,
    decision_value_by_k,
    earliest_actionable_k,
    evaluate_alarm,
    optimise_threshold,
    saving_interval,
    sweep,
)

# The reference point the write-up quotes, and two either side of it, because
# "how early" depends on what an escalation costs.
REFERENCE = CostModel(c_intervene=1.0, c_breach=10.0, effectiveness=0.5)
EARLINESS_COSTS = {
    "cheap": CostModel(0.5, 10.0, 0.5),
    "reference": REFERENCE,
    "expensive": CostModel(2.0, 10.0, 0.5),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="uci_servicenow")
    ap.add_argument("--arm", default="agg")
    args = ap.parse_args()

    run = ROOT / "artifacts" / args.log / args.arm
    val = pd.read_csv(run / "scored_val.csv")
    test = pd.read_csv(run / "scored_test.csv")
    print(f"alarm layer for {args.log}/{args.arm}: tuning on {val['case_id'].nunique():,} "
          f"validation cases, applying to {test['case_id'].nunique():,}")

    tau, _ = optimise_threshold(val, REFERENCE)
    at_test = evaluate_alarm(test, tau, REFERENCE)
    saving, lo, hi = saving_interval(test, tau, REFERENCE)
    print(f"  reference: tau {tau:.2f}, cost {at_test['mean_cost']:.3f}, "
          f"saving {saving:+.1%} [{lo:+.1%}, {hi:+.1%}]")

    by_k, earliest = [], {}
    for name, cost in EARLINESS_COSTS.items():
        d = decision_value_by_k(val, test, cost)
        earliest[name] = earliest_actionable_k(d)
        by_k.append(d.assign(cost=name, cost_ratio=cost.ratio))
        print(f"  {name} escalation ({cost.ratio:.2f}): first k worth acting on = {earliest[name]}")
    pd.concat(by_k, ignore_index=True).to_csv(run / "decision_by_k.csv", index=False)

    grid = sweep(val, test)
    grid.to_csv(run / "alarm_sweep.csv", index=False)
    clear = lambda c: int((grid[f"{c}_lo"] > 0).sum())  # noqa: E731
    summary = {
        "reference": {
            "tau_star": tau, "cost_model": REFERENCE.__dict__, **at_test,
            **baselines(test, REFERENCE),
            "saving": saving, "saving_lo": lo, "saving_hi": hi,
        },
        "earliest_actionable_k": earliest,
        "sweep_cells": len(grid),
        "cells_beating_trivial": int((grid["saving_vs_trivial"] > 1e-9).sum()),
        "cells_clearly_beating_trivial": clear("saving"),
        "cells_clearly_worse": int((grid["saving_hi"] < 0).sum()),
        "cells_flexible_beats_plain": int((grid["flex_saving"] > grid["saving_vs_trivial"] + 1e-9).sum()),
        "cells_flexible_worse": int((grid["flex_saving"] < grid["saving_vs_trivial"] - 1e-9).sum()),
        "tau_range": [float(grid["tau_star"].min()), float(grid["tau_star"].max())],
        "median_saving": float(grid["saving_vs_trivial"].median()),
        "median_saving_flexible": float(grid["flex_saving"].median()),
    }
    (run / "alarm_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(grid[["cost_ratio", "effectiveness", "tau_star", "saving_vs_trivial", "saving_lo",
                "saving_hi", "saving_at_half", "flex_saving"]].round(3).to_string(index=False))
    print(f"artifacts -> {run}")


if __name__ == "__main__":
    main()
