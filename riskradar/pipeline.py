"""One definition of "load, split, label, build prefixes" for every script.

Each runner used to carry its own copy of these steps, and the copies drifted:
the GRU was scored on BPI rows the tabular arm had excluded, so the two were
compared on different test sets. Everything that scores a model now starts from
`prepare`, which makes "the same rows" a property of the code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import pandas as pd

from .adapters import get_adapter
from .evaluation import fast_auc
from .logspec import LogSpec
from .prefix_log import (
    QueueHistory,
    assert_no_leakage,
    build_prefix_log,
    leakage_screen,
)
from .splitting import (
    TemporalSplit,
    build_case_index,
    random_case_split,
    slice_prefixes,
    temporal_case_split,
)

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PATHS = {
    "uci_servicenow": "incident_event_log.csv",
    "bpi2013": "csv_files/VINST cases incidents.csv",
}
# 99.3% of UCI cases start between 2016-03 and 2016-05; the 274 later cases are
# a thin, differently-behaved tail that would otherwise dominate the test
# window's calendar span while contributing almost none of its mass.
#
# BPI's window is not a convenience, it is what makes the label meaningful. Every
# case in that file closed between 2012-04-30 and 2012-05-22: it was sampled by
# closing date. A case opened weeks earlier is present only because it ran long,
# so it has already missed a 240h deadline by the time the window opens. All 886
# cases opened before 2012-04-22 breach, and opening date alone scores AUC 0.88.
# Keeping cases opened inside the window removes that.
DENSE_WINDOW = {
    "uci_servicenow": ("2016-02-01", "2016-06-01"),
    "bpi2013": ("2012-05-01", "2012-06-01"),
}
# BPI's incidents are all opened within a week of each other, so there is no
# earlier period to train on; see adapters/bpi2013.py.
DEFAULT_SPLIT_MODE = {"uci_servicenow": "temporal", "bpi2013": "random_case"}

FOLDS = ("train", "val", "calib", "test")


@dataclass
class Prepared:
    log: str
    adapter: ModuleType
    spec: LogSpec
    k_max: int
    split_mode: str
    split: TemporalSplit
    events: pd.DataFrame
    labels: pd.DataFrame
    case_index: pd.DataFrame
    prefix: pd.DataFrame
    folds: dict[str, pd.DataFrame]
    n_cases_total: int
    meta: dict = field(default_factory=dict)


def default_path(log: str) -> Path:
    return ROOT / DEFAULT_PATHS[log]


def screen_raw(raw: pd.DataFrame, labels: pd.DataFrame, spec: LogSpec, cases) -> pd.DataFrame:
    """Leakage screen on the raw log, restricted to `cases` (the training fold).

    Raises if a column the adapter feeds to the model points at the future. The
    full report is returned so a run can store what it was allowed to see.
    """
    raw = raw[raw[spec.case_id_col].astype(str).isin(set(cases))]
    report = leakage_screen(
        raw, spec.case_id_col, spec.order_cols, labels["y"], spec.timestamp_col
    )
    used = {
        *spec.static_cat_cols, *spec.dynamic_cat_cols, *spec.dynamic_num_cols,
        spec.activity_col, spec.resource_col,
    }
    report["used_by_model"] = report["column"].isin(used)
    bad = report[report["used_by_model"] & (report["verdict"] == "REJECT_FUTURE")]
    if len(bad):
        raise AssertionError(f"model inputs that describe the future: {list(bad['column'])}")
    return report


def start_date_auc(case_index: pd.DataFrame) -> float:
    """How well the opening date alone separates the outcome, 0.5 to 1.

    Near 0.5 is what a clean cohort looks like. High values mean the calendar
    is doing the predicting, either through drift or, as in BPI 2013, through how
    the file was sampled. A leakage screen over columns cannot see the second:
    no single column is wrong, the choice of rows is.
    """
    a = fast_auc(
        case_index["y"].to_numpy(), case_index["case_start_ts"].astype("int64").to_numpy()
    )
    return max(a, 1 - a)


def cut_at_deadline(prefix: pd.DataFrame, at_risk: pd.Series) -> pd.DataFrame:
    """Drop prefixes whose outcome the clock has already decided.

    Applied to every fold. Training or calibrating on rows that test excludes
    fits the model to an easier population than the one it is scored on.

    `_n_nonterm` becomes the number of scoreable prefixes for any case that was
    cut, so "reaches k_max" means "is still undecided at k_max" and the fixed
    cohort keeps the same members at every k.
    """
    out = prefix[at_risk].copy()
    was_cut = set(prefix.loc[~at_risk, "case_id"])
    kept = out.groupby("case_id")["k"].transform("size")
    cut = out["case_id"].isin(was_cut)
    out.loc[cut, "_n_nonterm"] = kept[cut]
    return out


def prepare(
    log: str,
    path: str | Path | None = None,
    split_mode: str | None = None,
    k_max: int | None = None,
    train_frac: float = 0.50,
    val_frac: float = 0.15,
    calib_frac: float = 0.10,
    seed: int = 42,
    open_cases: bool = False,
    screen: bool = False,
) -> Prepared:
    adapter = get_adapter(log)
    spec = adapter.SPEC
    k_max = int(k_max or spec.k_max)
    split_mode = split_mode or DEFAULT_SPLIT_MODE[log]

    raw = adapter.read_raw(str(path or default_path(log)))
    events = adapter.build_events(raw)
    case_index = build_case_index(events)
    n_total = len(case_index)
    if log in DENSE_WINDOW:
        lo, hi = DENSE_WINDOW[log]
        starts = case_index["case_start_ts"]
        case_index = case_index[(starts >= lo) & (starts < hi)]

    split_fn = temporal_case_split if split_mode == "temporal" else random_case_split
    split = split_fn(case_index, train_frac, calib_frac, val_frac=val_frac, seed=seed)

    labels = adapter.make_labels(events, spec, fit_cases=split.train)
    case_index = case_index.join(labels["y"], how="inner")

    queue = QueueHistory.from_raw(raw, spec)
    prefix = build_prefix_log(
        events, labels, spec, k_max=k_max, queue=queue, open_cases=open_cases
    )
    assert_no_leakage(prefix, adapter.FORBIDDEN)
    prefix = prefix[prefix["case_id"].isin(set(case_index.index))]

    meta: dict = {
        "share_past_deadline": None,
        "start_date_auc": {
            n: start_date_auc(case_index.loc[getattr(split, n)]) for n in FOLDS
        },
    }
    if hasattr(adapter, "mark_still_at_risk"):
        at_risk = adapter.mark_still_at_risk(prefix, labels.attrs["deadline_hours"])
        meta["share_past_deadline"] = float((~at_risk).mean())
        prefix = cut_at_deadline(prefix, at_risk)
    if screen:
        meta["leakage_report"] = screen_raw(raw, labels, spec, split.train)

    folds = {n: slice_prefixes(prefix, getattr(split, n)) for n in FOLDS}
    return Prepared(
        log=log, adapter=adapter, spec=spec, k_max=k_max, split_mode=split_mode,
        split=split, events=events, labels=labels, case_index=case_index,
        prefix=prefix, folds=folds, n_cases_total=n_total, meta=meta,
    )
