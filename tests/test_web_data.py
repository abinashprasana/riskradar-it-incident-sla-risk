"""The site may only quote what the study's artifacts say."""

import json
from pathlib import Path

import pandas as pd
import pytest

from riskradar.pipeline import default_path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "web" / "src" / "data"
UCI = ROOT / "artifacts" / "uci_servicenow" / "agg"


@pytest.fixture(scope="module")
def page():
    return json.loads((DATA / "page.json").read_text())


@pytest.fixture(scope="module")
def scored():
    return pd.read_csv(UCI / "scored_test.csv")


def test_page_matches_a_fresh_export(page):
    if not default_path("uci_servicenow").exists() or not default_path("bpi2013").exists():
        pytest.skip("raw logs not present")
    from scripts.export_web_data import contact_sheet
    from scripts.export_web_data import page as export

    assert json.loads(json.dumps(export())) == page
    assert json.loads(json.dumps(contact_sheet())) == json.loads(
        (DATA / "contact_sheet.json").read_text()
    )


def test_stories_are_what_they_claim(page):
    tau = page["act"]["alarm"]["tau_star"]
    want = {"caught": (True, True), "quiet": (False, False),
            "missed": (True, False), "false_alarm": (False, True)}
    for s in page["stories"]:
        alarmed = any(e["p"] >= tau for e in s["events"])
        assert (s["breached"], alarmed) == want[s["kind"]], s["id"]
        hours = [e["hour"] for e in s["events"]]
        assert hours == sorted(hours) and hours[-1] <= s["closed_hour"]


def test_contact_sheet_is_the_whole_long_cohort(page, scored):
    frames = json.loads((DATA / "contact_sheet.json").read_text())["frames"]
    assert len(frames) == page["study"]["long_tickets"]
    y = scored.drop_duplicates("case_id").set_index("case_id")["y"]
    assert all(y[case] == breached and len(p) == 8 for case, breached, p in frames)
