"""Render the earliness figures and the headline comparison table.

    python scripts/make_figures.py

Reads `artifacts/` and writes to `reports/`; `scripts/run_all.py` runs it last.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ART = ROOT / "artifacts"
REP = ROOT / "reports"

C_FIXED = "#c1121f"
C_VAR = "#457b9d"
C_LEAK = "#8d99ae"
C_BASE = "#e9c46a"
C_RAND = "#2a9d8f"


def _load(rel: str):
    d = ART / rel
    return (
        pd.read_csv(d / "per_k.csv"),
        json.loads((d / "metrics.json").read_text()),
    )


def figure_uci(leaky: dict) -> None:
    per_k, _ = _load("uci_servicenow/agg")
    fixed = per_k[per_k["cohort"] == "fixed"].sort_values("k")
    var = per_k[per_k["cohort"] == "variable"].sort_values("k")

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(8.2, 7.0), sharex=True, gridspec_kw={"height_ratios": [2.6, 1]}
    )
    ax.axhline(leaky["roc_auc"], ls="--", lw=1.6, color=C_LEAK,
               label=f"as-shipped, leaky evaluation ({leaky['roc_auc']:.3f})")
    ax.plot(var["k"], var["auc"], "o-", color=C_VAR, lw=2, ms=6,
            label="variable cohort (all prefixes at k)")
    ax.plot(fixed["k"], fixed["auc"], "o-", color=C_FIXED, lw=2.4, ms=7,
            label="fixed cohort (cases reaching k=8)")
    ax.axhline(0.5, color="#adb5bd", lw=1, ls=":")
    ax.set_ylabel("ROC-AUC on held-out test period")
    ax.set_ylim(0.45, 1.0)
    ax.set_title(
        "How early can an SLA breach be called?\n"
        "UCI ServiceNow incidents, prefix-based, out-of-time split",
        fontsize=11.5, loc="left",
    )
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.95)
    ax.grid(alpha=0.25)

    # The variable cohort's climb is mostly composition, not skill: short cases
    # exhaust and the survivors are the breach-prone ones.
    ax2.bar(var["k"], var["base_rate_k"], color=C_BASE, edgecolor="white", width=0.6,
            label="variable cohort base rate")
    ax2.plot(fixed["k"], fixed["base_rate_k"], "o-", color=C_FIXED, lw=2, ms=5,
             label="fixed cohort base rate (constant by construction)")
    ax2.set_xlabel("prefix length k (events observed)")
    ax2.set_ylabel("breach rate")
    ax2.set_ylim(0, 1)
    ax2.legend(fontsize=8, loc="upper left", framealpha=0.95)
    ax2.grid(alpha=0.25)
    for a in (ax, ax2):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(REP / "earliness_curve_uci.png", dpi=160)
    print(f"wrote {REP / 'earliness_curve_uci.png'}")


def figure_split_protocol() -> None:
    """What the evaluation protocol alone does to the same model."""
    honest, _ = _load("uci_servicenow/agg")
    rand, _ = _load("uci_servicenow/agg_randomsplit")
    f = lambda d: d[d["cohort"] == "fixed"].sort_values("k")  # noqa: E731

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(f(honest)["k"], f(honest)["auc"], "o-", color=C_FIXED, lw=2.4, ms=7,
            label="out-of-time split")
    ax.plot(f(rand)["k"], f(rand)["auc"], "s--", color=C_RAND, lw=2, ms=6,
            label="random case split (optimistic)")
    ax.set_title("UCI ServiceNow: what the split protocol costs", fontsize=10.5, loc="left")
    ax.set_xlabel("prefix length k")
    ax.set_ylabel("ROC-AUC, fixed cohort")
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(REP / "split_protocol.png", dpi=160)
    print(f"wrote {REP / 'split_protocol.png'}")


def figure_decision() -> None:
    """Saving from acting at k, which is what 'how early' is read from."""
    d = pd.read_csv(ART / "uci_servicenow/agg/decision_by_k.csv")
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for (name, g), color in zip(d.groupby("cost", sort=False), (C_VAR, C_FIXED, C_BASE)):
        ax.plot(g["k"], 100 * g["saving"], "o-", color=color, lw=2,
                label=f"{name}: escalating costs {g['cost_ratio'].iloc[0]:.2f} of a breach")
        ax.fill_between(g["k"], 100 * g["saving_lo"], 100 * g["saving_hi"], color=color, alpha=0.15)
    ax.axhline(0, color="#495057", lw=1)
    ax.set_title("What deciding at event k saves over the better of\n"
                 "escalating everything or nothing (95% interval)", fontsize=10.5, loc="left")
    ax.set_xlabel("events observed when the decision is made")
    ax.set_ylabel("cost saved, %")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(REP / "decision_by_k.png", dpi=160)
    print(f"wrote {REP / 'decision_by_k.png'}")


def figure_encoding() -> None:
    """Aggregation vs index encoding, with the learner held fixed at logreg."""
    pairs = [
        ("UCI ServiceNow (out-of-time split)", "uci_servicenow/agg_logreg",
         "uci_servicenow/index", "uci_servicenow/agg"),
        ("BPI 2013 (random split, unbiased cohort)", "bpi2013/agg_logreg", "bpi2013/index", "bpi2013/agg"),
    ]
    f = lambda d: d[d["cohort"] == "fixed"].sort_values("k")  # noqa: E731

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), sharey=True)
    for ax, (title, agg_l, idx_l, agg_best) in zip(axes, pairs):
        a, _ = _load(agg_l)
        i, _ = _load(idx_l)
        b, mb = _load(agg_best)
        ax.plot(f(a)["k"], f(a)["auc"], "o-", color=C_FIXED, lw=2.2, ms=6,
                label="aggregation + logreg")
        ax.plot(f(i)["k"], f(i)["auc"], "s--", color=C_VAR, lw=2.2, ms=6,
                label="index + logreg")
        ax.plot(f(b)["k"], f(b)["auc"], "^:", color=C_RAND, lw=1.8, ms=6, alpha=0.9,
                label=f"aggregation + {mb['selected_model']} (best arm)")
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xlabel("prefix length k")
        ax.grid(alpha=0.25)
        ax.set_ylim(0.5, 1.0)
        ax.legend(fontsize=8.5, loc="upper left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("ROC-AUC, fixed cohort")

    fig.tight_layout()
    fig.savefig(REP / "encoding_comparison.png", dpi=160, bbox_inches="tight")
    print(f"wrote {REP / 'encoding_comparison.png'}")


def table(leaky: dict) -> None:
    f = lambda rel, i: float(  # noqa: E731
        _load(rel)[0].query("cohort == 'fixed'").sort_values("k").iloc[i]["auc"]
    )
    pw = lambda rel: _load(rel)[1]["test_variable_cohort"]["prefix_weighted_auc"]  # noqa: E731
    rows = [("UCI", "v1 as shipped: whole-trace features, random split",
             "one row per finished incident", leaky["roc_auc"])]
    for log, d in (("UCI", "uci_servicenow"), ("BPI 2013", "bpi2013")):
        k_max = _load(f"{d}/agg")[1]["k_max"]
        rows += [
            (log, "headline, all prefixes", "prefix-weighted", pw(f"{d}/agg")),
            (log, "original recipe, all prefixes", "prefix-weighted", pw(f"{d}/agg_original")),
            (log, "headline, one decision per ticket at k=1", "every test incident",
             _load(f"{d}/agg")[1]["test_case_level_at_k1"]["auc"]),
            (log, "headline, fixed cohort k=1", "long incidents only", f(f"{d}/agg", 0)),
            (log, f"headline, fixed cohort k={k_max}", "same incidents", f(f"{d}/agg", -1)),
            (log, f"control: aggregation + logreg, k={k_max}", "fixed cohort", f(f"{d}/agg_logreg", -1)),
            (log, f"control: index + logreg, k={k_max}", "fixed cohort", f(f"{d}/index", -1)),
        ]
    rows += [
        ("UCI", "headline recipe, random split, fixed cohort k=1", "ablation: optimistic protocol",
         f("uci_servicenow/agg_randomsplit", 0)),
        ("UCI", "headline recipe, random split, fixed cohort k=8", "ablation: optimistic protocol",
         f("uci_servicenow/agg_randomsplit", -1)),
    ]
    t = pd.DataFrame(rows, columns=["log", "arm", "what it measures", "ROC-AUC"])
    t["ROC-AUC"] = t["ROC-AUC"].round(4)
    t.to_csv(REP / "headline_comparison.csv", index=False)
    print(t.to_string(index=False))


def main() -> None:
    REP.mkdir(exist_ok=True)
    leaky = json.loads((ART / "baseline_leaky" / "metrics.json").read_text())
    figure_uci(leaky)
    figure_split_protocol()
    figure_decision()
    figure_encoding()
    table(leaky)


if __name__ == "__main__":
    main()
