"""Features must not change when the future is deleted.

A name-based check can only catch a forbidden column. It cannot catch an
allowed column whose *value* was read from a later event, which is what
`groupby().first()` did here: it skips blanks, so a field empty at event 1 was
filled from whichever later event first populated it.

So this compares two worlds. In one the log is complete. In the other every
raw row after a cut-off time is deleted, as it would be for someone scoring the
queue at that moment. Every prefix visible in both must have identical features.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riskradar.adapters import get_adapter
from riskradar.logspec import feature_columns
from riskradar.pipeline import default_path
from riskradar.prefix_log import QueueHistory, build_prefix_log

CUTS = {
    "uci_servicenow": ["2016-03-10 12:00", "2016-04-15 09:00", "2016-05-20 17:00"],
    "bpi2013": ["2012-04-28 12:00", "2012-05-08 12:00"],
}
TS = {"uci_servicenow": "sys_updated_at", "bpi2013": "ts"}


def _prefixes(log, adapter, raw):
    kw = {"drop_censored": False} if log == "bpi2013" else {}
    events = adapter.build_events(raw, **kw)
    # Labels are irrelevant to the comparison and undefined for open cases.
    y = pd.DataFrame({"y": 0}, index=events["case_id"].unique())
    queue = QueueHistory.from_raw(raw, adapter.SPEC)
    prefix = build_prefix_log(events, y, adapter.SPEC, queue=queue, open_cases=True)
    return prefix.set_index(["case_id", "k"])


@pytest.fixture(scope="module", params=sorted(CUTS))
def world(request):
    log = request.param
    path = default_path(log)
    if not path.exists():
        pytest.skip(f"missing {path}")
    adapter = get_adapter(log)
    raw = adapter.read_raw(str(path))
    return log, adapter, raw, _prefixes(log, adapter, raw)


@pytest.mark.parametrize("i", range(3))
def test_features_survive_deleting_the_future(world, i):
    log, adapter, raw, full = world
    if i >= len(CUTS[log]):
        pytest.skip("fewer cuts for this log")
    cut = pd.Timestamp(CUTS[log][i])
    live = _prefixes(log, adapter, raw[raw[TS[log]] <= cut])
    then = full[full["event_ts"] <= cut]
    # Counts, not sets: pytest would otherwise diff thousands of tuples.
    missing = (len(then.index.difference(live.index)), len(live.index.difference(then.index)))
    assert len(then) > 300 and missing == (0, 0), (len(then), missing)

    live = live.loc[then.index]
    differs = {}
    for c in feature_columns(then):
        a, b = then[c], live[c]
        n = int((~((a == b) | (a.isna() & b.isna()))).sum())
        if n:
            differs[c] = n
    assert not differs, f"features that used the future, with row counts: {differs}"
