"""Numbers quoted in the documentation must be the ones in artifacts/."""

from __future__ import annotations

import pytest

from scripts.render_docs import ART, DOCS, MARK, ROOT, facts, render


@pytest.mark.parametrize("name", DOCS)
def test_quoted_numbers_match_the_artifacts(name):
    if not (ART / "bpi2013" / "gru" / "metrics.json").exists():
        pytest.skip("artifacts are incomplete; run scripts/run_all.py")
    text = (ROOT / name).read_text(encoding="utf-8")
    assert MARK.search(text)
    assert render(text, facts())[1] == []


def test_render_reports_stale_and_unknown_values():
    text = "a <!--v:x-->1<!--/v--> b <!--v:nope-->2<!--/v-->"
    new, problems = render(text, {"x": "3"})
    assert "<!--v:x-->3<!--/v-->" in new and len(problems) == 2


def test_the_auc_badge_is_current():
    # A badge is an image link, so it cannot carry the marker the other numbers use.
    assert f"held--out%20AUC-{facts()['uci.agg.pw']}-" in (ROOT / "README.md").read_text(encoding="utf-8")
