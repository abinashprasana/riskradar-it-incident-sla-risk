"""Fill the numbers in the documentation from `artifacts/`.

    python scripts/render_docs.py           # rewrite the numbers
    python scripts/render_docs.py --check   # fail if any number is out of date

A figure in the text is written as `<!--v:key-->0.123<!--/v-->`. The markers are
invisible on GitHub. A re-run of the pipeline therefore updates the prose too,
and a stale number fails the test suite instead of surviving in a README.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DOCS = ("README.md", "docs/MODEL_CARD.md", "docs/RESEARCH_NOTES.md")
MARK = re.compile(r"<!--v:([\w.\-]+)-->(.*?)<!--/v-->", re.S)

LOGS = {"uci": "uci_servicenow", "bpi": "bpi2013"}


def _json(*parts) -> dict:
    return json.loads(ART.joinpath(*parts).read_text())


def _signed(v: float, nd: int = 3) -> str:
    return f"{v:+.{nd}f}".replace("-", "−")


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%".replace("-", "−")


def facts() -> dict[str, str]:
    """Every value the documentation may quote, already formatted."""
    f: dict[str, str] = {"leaky.auc": f"{_json('baseline_leaky', 'metrics.json')['roc_auc']:.3f}"}

    for s, log in LOGS.items():
        arms = {p.parent.name for p in (ART / log).glob("*/per_k.csv")}
        for arm in sorted(arms):
            d = pd.read_csv(ART / log / arm / "per_k.csv")
            for _, r in d.iterrows():
                key = f"{s}.{arm}.{r['cohort']}.k{int(r['k'])}"
                f[key] = f"{r['auc']:.3f}"
                f[f"{key}.ci"] = f"{r['auc_lo']:.3f} to {r['auc_hi']:.3f}"
                f[f"{key}.n"] = f"{int(r['n_k']):,}"
                f[f"{key}.breach"] = f"{r['base_rate_k']:.3f}"
                f[f"{key}.ece"] = f"{r['ece']:.3f}"
            v = d[d["cohort"] == "variable"]
            f[f"{s}.{arm}.pw"] = f"{(v['auc'] * v['n_k']).sum() / v['n_k'].sum():.3f}"

        m = _json(log, "agg", "metrics.json")
        names = {"xgboost": "XGBoost", "random_forest": "random forest",
                 "logreg": "logistic regression"}
        f[f"{s}.learner"] = " + ".join(names[n] for n in m["selected_model"].split("+"))
        r = m["recipe"]
        f[f"{s}.weighting"] = (
            f"one vote per {'ticket' if r['case_weight'] else 'prefix'}, "
            f"classes {'balanced' if r['class_weight'] else 'as they come'}"
        )
        for k in ("n_cases_total", "n_cases_dense_window", "n_prefixes_total"):
            f[f"{s}.{k}"] = f"{m[k]:,}"
        for fold in ("train", "val", "calib", "test"):
            f[f"{s}.n_{fold}"] = f"{m['split'][f'n_{fold}_cases']:,}"
            f[f"{s}.breach_{fold}"] = f"{m['breach_rate_by_fold_cases'][fold]:.3f}"
            f[f"{s}.prefix_breach_{fold}"] = f"{m['base_rate_by_fold'][fold]:.3f}"
            f[f"{s}.date_auc_{fold}"] = f"{m['start_date_auc_by_fold'][fold]:.3f}"
        run = m["including_cases_running_at_boundary"]
        if run:
            f[f"{s}.running.n"] = f"{run['n_running_cases']:,}"
            f[f"{s}.running.auc"] = f"{run['prefix_weighted_auc_with_running']:.3f}"

        c = pd.read_csv(ART / log / "selection" / "candidates.csv")
        f[f"{s}.sel.n"] = str(len(c))
        for _, r in c.iterrows():
            f[f"{s}.sel.{r['candidate'].replace('+', '.')}.mean"] = f"{r['mean']:.3f}"
            f[f"{s}.sel.{r['candidate'].replace('+', '.')}.gain"] = _signed(r["mean_gain"])
            f[f"{s}.sel.{r['candidate'].replace('+', '.')}.worst"] = _signed(r["worst_change"])
        won = c.set_index("candidate").loc[_json(log, "selection", "chosen.json")["chosen"]]
        f[f"{s}.sel.chosen.gain"] = _signed(won["mean_gain"])
        f[f"{s}.sel.chosen.worst"] = _signed(won["worst_change"])

        def diffs(frame: pd.DataFrame, prefix: str) -> None:
            for _, r in frame.iterrows():
                key = f"{prefix}.{r['cohort']}." + (f"k{int(r['k'])}" if r["k"] else "all")
                f[key] = _signed(r["auc_a_minus_b"])
                f[f"{key}.ci"] = f"{_signed(r['lo'])} to {_signed(r['hi'])}"

        diffs(pd.read_csv(ART / log / "agg" / "vs_original.csv"), f"{s}.vs_original")
        g = pd.read_csv(ART / log / "gru" / "comparison.csv")
        for model, d in g.groupby("model"):
            diffs(d, f"{s}.{model}_vs_tabular")
        gm = _json(log, "gru", "metrics.json")
        f[f"{s}.gru.params"] = f"{gm['n_parameters']:,}"
        f[f"{s}.gru.seed_mean"] = f"{gm['test_auc_mean']:.3f}"
        f[f"{s}.gru.seed_sd"] = f"{gm['test_auc_std']:.3f}"
        w = gm["blend_weights"]
        f[f"{s}.blend.w_early"], f[f"{s}.blend.w_late"] = f"{w['w_early']:.1f}", f"{w['w_late']:.1f}"
        f[f"{s}.blend.sel_gain"] = _signed(w["mean_gain"])

        cal = _json(log, "agg", "calibration_summary.json")
        f[f"{s}.prior.em"] = f"{cal['em_prior_estimate']:.3f}"
        f[f"{s}.prior.calib"] = f"{cal['calib_prior']:.3f}"
        f[f"{s}.prior.test"] = f"{cal['test_prior']:.3f}"
        for key, v in cal["by_calibrator"].items():
            name, cohort = key.split("|")
            f[f"{s}.cal.{name}.{cohort}"] = f"{v['ece']:.3f}"
            f[f"{s}.cal.{name}.{cohort}.rms"] = f"{v['rmsce_debiased']:.3f}"

        for d in _json(log, "agg", "conformal_summary.json").values():
            level = f"{round(100 * d['nominal_coverage'])}"
            for method in ("standard", "label_conditional", "adaptive", "adaptive_no_delay"):
                for k, v in d[method].items():
                    f[f"{s}.conf.{level}.{method}.{k}"] = (
                        f"{v:.2f}" if k == "mean_set_size" else _pct(v)
                    )

        a = _json(log, "agg", "alarm_summary.json")
        ref = a["reference"]
        for k in ("tau_star", "never_alarm", "always_alarm_at_k1", "mean_alarm_k"):
            f[f"{s}.alarm.{k}"] = f"{ref[k]:.2f}"
        f[f"{s}.alarm.mean_cost"] = f"{ref['mean_cost']:.2f}"
        for k in ("saving", "saving_lo", "saving_hi", "recall", "precision", "alarm_rate"):
            f[f"{s}.alarm.{k}"] = _pct(ref[k])
        for k in ("sweep_cells", "cells_beating_trivial", "cells_clearly_beating_trivial",
                  "cells_clearly_worse", "cells_flexible_beats_plain", "cells_flexible_worse"):
            f[f"{s}.alarm.{k}"] = str(a[k])
        for name, k in a["earliest_actionable_k"].items():
            f[f"{s}.earliest.{name}"] = "never" if k is None else str(k)
        by_k = pd.read_csv(ART / log / "agg" / "decision_by_k.csv")
        for _, r in by_k.iterrows():
            key = f"{s}.act.{r['cost']}.k{int(r['k'])}"
            f[key] = _pct(r["saving"])
            f[f"{key}.ci"] = f"{_pct(r['saving_lo'])} to {_pct(r['saving_hi'])}"

    for log, v in _json("order_ablation", "verdict.json").items():
        s = "uci" if log.startswith("uci") else "bpi"
        f[f"{s}.order.cv"] = _signed(v["mean_delta"], 4)
        f[f"{s}.order.insample"] = _signed(v["mean_insample_delta"], 4)

    leaks = json.loads((ROOT / "web" / "src" / "data" / "page.json").read_text())["leaks"]
    for r in leaks["backfill"]:
        f[f"backfill.{r['column']}"] = _pct(r["populated_at_k1"])
    f["backfill.knowledge"] = _pct(leaks["knowledge"]["true_from_start"])
    for r in leaks["drift"]:
        f[f"drift.{r['month']}"] = f"{r['breach']:.3f}"

    err = _json("uci_servicenow", "agg", "error_analysis.json")
    f["uci.elapsed_auc"] = f"{err['elapsed_h_auc_at_k1']:.3f}"
    return f


def render(text: str, values: dict[str, str]) -> tuple[str, list[str]]:
    problems = []

    def fill(m: re.Match) -> str:
        key, old = m.groups()
        new = values.get(key)
        if new is None:
            problems.append(f"no such value: {key}")
            return m.group(0)
        if new != old:
            problems.append(f"{key}: text says {old!r}, artifacts say {new!r}")
        return f"<!--v:{key}-->{new}<!--/v-->"

    return MARK.sub(fill, text), problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", metavar="PREFIX", help="print the values under a prefix")
    args = ap.parse_args()

    values = facts()
    if args.list is not None:
        print("\n".join(f"{k} = {v}" for k, v in values.items() if k.startswith(args.list)))
        return
    failed = False
    for name in DOCS:
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        new, problems = render(text, values)
        missing = [p for p in problems if p.startswith("no such")]
        if args.check:
            failed |= bool(problems)
            print(f"{name}: {len(MARK.findall(text))} values, {len(problems)} wrong")
            print("".join(f"  {p}\n" for p in problems), end="")
        else:
            failed |= bool(missing)
            path.write_text(new, encoding="utf-8", newline="\n")
            print(f"{name}: updated {len(problems) - len(missing)}")
            print("".join(f"  {p}\n" for p in missing), end="")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
