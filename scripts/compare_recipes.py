"""Did the chosen recipe actually beat the original on the test period?

    python scripts/compare_recipes.py --log uci_servicenow

Paired bootstrap on identical rows. Selection happened elsewhere, so this can
only report the answer, not influence it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskradar.evaluation import paired_auc_difference  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="uci_servicenow")
    args = ap.parse_args()

    art = ROOT / "artifacts" / args.log
    new, old = (pd.read_csv(art / arm / "scored_test.csv") for arm in ("agg", "agg_original"))
    df = new.merge(old[["case_id", "k", "p"]], on=["case_id", "k"], suffixes=("", "_original"),
                   validate="one_to_one")
    assert len(df) == len(new) == len(old), "the two arms were scored on different rows"

    fixed = df[df["_n_nonterm"] >= df["k"].max()]
    out = pd.concat(
        [paired_auc_difference(d, "p", "p_original").assign(cohort=c)
         for c, d in (("variable", df), ("fixed", fixed))],
        ignore_index=True,
    )
    out.to_csv(art / "agg" / "vs_original.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
