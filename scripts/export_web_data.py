"""Export what the KAIROS site shows, straight from the study's own results.

    python scripts/export_web_data.py

Reads `artifacts/` and the raw logs; no model is refitted. Writes to
`web/src/data/`, which the site imports at build time:

    page.json            every figure quoted or drawn on the page
    contact_sheet.json   score at each event for the 478 long test tickets

Figures from before the errors were fixed live in `legacy/published_before.json`,
with the commit they came from.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskradar.pipeline import default_path, prepare  # noqa: E402

ART = ROOT / "artifacts"
DEFAULT_OUT = ROOT / "web" / "src" / "data"
UCI, BPI = "uci_servicenow", "bpi2013"

# Real test tickets the tray follows. Two the model got right and two it did not,
# because showing only the first kind would be advertising.
STORIES = (
    ("INC0027551", "caught"),
    ("INC0030414", "quiet"),
    ("INC0033426", "missed"),
    ("INC0033360", "false_alarm"),
)


def _json(*parts) -> dict:
    return json.loads(ART.joinpath(*parts).read_text())


def _csv(*parts) -> pd.DataFrame:
    return pd.read_csv(ART.joinpath(*parts))


def _round(obj, nd: int = 4):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, nd) for v in obj]
    return obj


def curve(log: str, arm: str, cohort: str) -> list[dict]:
    d = _csv(log, arm, "per_k.csv")
    d = d[d["cohort"] == cohort]
    return [
        {"k": int(r.k), "auc": r.auc, "lo": r.auc_lo, "hi": r.auc_hi,
         "n": int(r.n_k), "breach": r.base_rate_k}
        for r in d.itertuples()
    ]


def difference(frame: pd.DataFrame, k: int = 0) -> dict:
    """A paired difference row; k = 0 is the average over all prefixes."""
    r = frame[(frame["cohort"] == "variable") & (frame["k"] == k)].iloc[0]
    return {"value": r["auc_a_minus_b"], "lo": r["lo"], "hi": r["hi"]}


def acting(log: str) -> dict:
    d = _csv(log, "agg", "decision_by_k.csv")
    s = _json(log, "agg", "alarm_summary.json")
    ref = s["reference"]
    return {
        "by_cost": {
            name: {
                "cost_ratio": float(g["cost_ratio"].iloc[0]),
                "earliest": s["earliest_actionable_k"][name],
                "steps": [{"k": int(r.k), "n": int(r.n), "saving": r.saving,
                           "lo": r.saving_lo, "hi": r.saving_hi} for r in g.itertuples()],
            }
            for name, g in d.groupby("cost", sort=False)
        },
        "alarm": {k: ref[k] for k in (
            "tau_star", "mean_cost", "never_alarm", "always_alarm_at_k1", "saving",
            "saving_lo", "saving_hi", "recall", "precision", "alarm_rate")},
        "settings": s["sweep_cells"],
        "settings_won": s["cells_clearly_beating_trivial"],
        "settings_lost": s["cells_clearly_worse"],
    }


def stories(P, tau: float) -> list[dict]:
    scored = _csv(UCI, "agg", "scored_test.csv")
    out = []
    for case, kind in STORIES:
        s = scored[scored["case_id"] == case].sort_values("k")
        ev = P.events[P.events["case_id"] == case].sort_values("event_idx").head(len(s))
        opened = ev["_case_start_ts"].iloc[0]
        hours = lambda t: (t - opened).total_seconds() / 3600  # noqa: E731
        events = [
            {"hour": max(0.0, hours(e.event_ts)), "state": e.activity,
             "team": None if pd.isna(e.resource) else e.resource, "p": float(p)}
            for e, p in zip(ev.itertuples(), s["p"], strict=True)
        ]
        over = [i for i, e in enumerate(events, 1) if e["p"] >= tau]
        out.append({
            "id": case, "kind": kind, "breached": bool(s["y"].iloc[0]),
            "closed_hour": hours(ev["_case_end_ts"].iloc[0]),
            "alarm_at": over[0] if over else None, "events": events,
        })
    return out


def leaks(P) -> dict:
    """What each data problem touched, measured on the raw log every time."""
    spec, raw = P.spec, P.adapter.read_raw(str(default_path(UCI)))
    g = raw.sort_values([spec.case_id_col, *spec.order_cols], kind="stable").groupby(spec.case_id_col)
    first, last = (f.set_index(spec.case_id_col) for f in (g.head(1), g.tail(1)))

    cols = list(spec.static_cat_cols)
    late = (first[cols].isna() & g[cols].first().reindex(first.index).notna()).any(axis=1)
    used = last["knowledge"].astype(str) == "True"
    backfill = []
    for c in ("closed_at", "closed_code", "resolved_by", "resolved_at"):
        known = first[c].notna()
        backfill.append({"column": c, "populated_at_k1": float(known.mean()),
                         "equals_final": float((first[c] == last[c])[known].mean())})

    start = P.events.groupby("case_id")["_case_start_ts"].first()
    month = P.labels["y"].groupby(start.dt.strftime("%Y-%m")).mean()

    before = json.loads((ROOT / "legacy" / "published_before.json").read_text())
    out = {
        "late_fields": {"tickets": int(late.sum())},
        "arrivals": {"tickets": int(P.events.attrs["n_cases_dropped_all_terminal"])},
        "knowledge": {
            "true_from_start": float((first.loc[used, "knowledge"].astype(str) == "True").mean()),
            "auc_before": before["knowledge_flag"]["auc"],
            "auc_after": pooled(UCI, "agg_original"),
        },
        "backfill": backfill,
        "drift": [{"month": m, "breach": float(month[m])} for m in ("2016-03", "2016-04", "2016-05")],
    }
    if default_path(BPI).exists():
        from riskradar.adapters import get_adapter

        ad = get_adapter(BPI)
        ev = ad.load_events(str(default_path(BPI)))
        y = ad.make_labels(ev)["y"]
        early = ev.groupby("case_id")["_case_start_ts"].first() < "2012-04-22"
        out["bpi_sampling"] = {
            "tickets": int(early.sum()), "breached": float(y[early].mean()),
            "auc_before": before["bpi_sampling"]["auc"], "auc_after": pooled(BPI, "agg"),
        }
    return out


def pooled(log: str, arm: str) -> float:
    return _json(log, arm, "metrics.json")["test_variable_cohort"]["prefix_weighted_auc"]


def evidence(log: str) -> dict:
    cal = _json(log, "agg", "calibration_summary.json")
    con = _json(log, "agg", "conformal_summary.json")["eps=0.1"]
    gru = _csv(log, "gru", "comparison.csv")
    scored = _csv(log, "agg", "scored_test.csv")
    slow = scored[(scored["_n_nonterm"] >= scored["k"].max()) & (scored["k"] == 1)]
    return {
        "learner": _json(log, "agg", "metrics.json")["selected_model"].split("+"),
        "auc": pooled(log, "agg"),
        "auc_original": pooled(log, "agg_original"),
        "vs_original": difference(_csv(log, "agg", "vs_original.csv")),
        "candidates": len(_csv(log, "selection", "candidates.csv")),
        "gru": difference(gru[gru["model"] == "gru"]),
        "blend": difference(gru[gru["model"] == "blend"]),
        "ece": {k: cal["by_calibrator"][f"{k}|variable"]["ece"]
                for k in ("uncalibrated", "platt", "isotonic", "beta")},
        # Average score against the true share: over everything, then long tickets at event 1.
        "share": {"scored": float(scored["p"].mean()), "true": float(scored["y"].mean())},
        "share_long": {"scored": float(slow["p"].mean()), "true": float(slow["y"].mean())},
        "coverage": {m: {k: con[m][k] for k in ("coverage", "coverage_breach", "decided_rate")}
                     for m in ("standard", "label_conditional", "adaptive")},
    }


def page() -> dict:
    P = prepare(UCI)
    m, b = _json(UCI, "agg", "metrics.json"), _json(BPI, "agg", "metrics.json")
    act = acting(UCI)
    return _round({
        "study": {
            "test_tickets": m["split"]["n_test_cases"],
            "train_tickets": m["split"]["n_train_cases"],
            "tickets": m["n_cases_dense_window"],
            "moments": m["n_prefixes_total"],
            "test_from": m["split"]["test_boundary"][:10],
            "breach_rate": m["breach_rate_by_fold_cases"]["test"],
            "long_tickets": curve(UCI, "agg", "fixed")[0]["n"],
            "bpi_tickets": b["n_cases_dense_window"],
            "bpi_test_tickets": b["split"]["n_test_cases"],
            "v1_auc": _json("baseline_leaky", "metrics.json")["roc_auc"],
            "random_split_auc": pooled(UCI, "agg_randomsplit"),
        },
        "strip": {"queue": curve(UCI, "agg", "variable"), "long": curve(UCI, "agg", "fixed")},
        "act": act,
        "act_bpi": acting(BPI),
        "stories": stories(P, act["alarm"]["tau_star"]),
        "leaks": leaks(P),
        "evidence": {"uci": evidence(UCI), "bpi": evidence(BPI)},
    })


def contact_sheet() -> dict:
    """Only tickets that reach k_max, so the same frames re-rank at every step."""
    d = _csv(UCI, "agg", "scored_test.csv")
    d = d[d["_n_nonterm"] >= d["k"].max()].sort_values(["case_id", "k"])
    return {
        "frames": [
            [case, int(g["y"].iloc[0]), [round(float(p), 3) for p in g["p"]]]
            for case, g in d.groupby("case_id")
        ]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    (out / "page.json").write_text(json.dumps(page(), indent=1), encoding="utf-8")
    (out / "contact_sheet.json").write_text(json.dumps(contact_sheet(), separators=(",", ":")))
    for f in sorted(out.glob("*.json")):
        print(f"  {f.name}  {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
