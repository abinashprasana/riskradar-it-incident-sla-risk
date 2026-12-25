"""Recipes, comparisons, and the guards around writing results."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest

from riskradar.evaluation import (
    debiased_calibration_error,
    expected_calibration_error,
    paired_auc_difference,
    prefix_weighted_auc,
)
from riskradar.models import Recipe, SeedAverage
from riskradar.pipeline import screen_raw
from riskradar.splitting import rolling_origin_folds
from scripts.run_all import ROOT, steps
from scripts.run_experiment import arm_name, guard_output


def args(**kw):
    base = dict(log="uci_servicenow", encoding="agg", recipe="chosen", learner=None,
                split_mode=None, seed=42)
    return argparse.Namespace(**{**base, **kw})


# --- output directories -------------------------------------------------


def test_every_option_gets_its_own_directory():
    variants = [args(), args(recipe="original"), args(learner="logreg"), args(encoding="index"),
                args(split_mode="random_case"), args(seed=7)]
    assert len({arm_name(a) for a in variants}) == len(variants)
    assert arm_name(args()) == "agg"
    assert arm_name(args(split_mode="temporal")) == "agg"


def test_guard_blocks_a_different_config_and_allows_a_rerun(tmp_path):
    (tmp_path / "run_config.json").write_text(json.dumps({"config": {"seed": 42}}))
    guard_output(tmp_path, {"seed": 42}, force=False)
    guard_output(tmp_path, {"seed": 7}, force=True)
    with pytest.raises(SystemExit, match="different experiment"):
        guard_output(tmp_path, {"seed": 7}, force=False)


def test_run_all_only_names_scripts_that_exist_and_steps_already_planned():
    done: set[str] = set()
    for s in steps():
        assert (ROOT / "scripts" / s.cmd.split()[0]).exists(), s.cmd
        assert set(s.needs) <= done, s.name
        done.add(s.name)
        assert s.cmd.startswith("run_experiment") <= ("--force" in s.cmd), s.name
    assert not any("gru" in n for s in steps(gru=False) for n in (s.name, *s.needs))


# --- recipes ------------------------------------------------------------


def test_case_weights_give_each_incident_one_vote():
    px = pd.DataFrame({"case_id": ["a", "a", "a", "b"], "k": [1, 2, 3, 1]})
    w = Recipe(case_weight=True).weights(px)
    assert px.assign(w=w).groupby("case_id")["w"].sum().tolist() == pytest.approx([1, 1])
    assert Recipe().weights(px) is None


def test_recipe_round_trips_through_the_selection_file(tmp_path):
    r = Recipe(case_weight=True, params=(("max_depth", 4),))
    f = tmp_path / "chosen.json"
    f.write_text(json.dumps({"recipe": r.as_dict()}))
    assert Recipe.load(f) == r


def test_recipe_drops_only_the_load_features_it_declines():
    X = pd.DataFrame(columns=["num__k", "num__open_cases", "num__arrivals_24h", "num__arrivals_7d"])
    assert list(Recipe().columns(X)) == ["num__k", "num__arrivals_24h", "num__arrivals_7d"]
    assert list(Recipe(open_cases=True, arrivals=False).columns(X)) == ["num__k", "num__open_cases"]


def test_seed_average_is_the_mean_of_its_members():
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(0)
    X, y = rng.random((60, 3)), rng.integers(0, 2, 60)
    m = SeedAverage(RandomForestClassifier(n_estimators=5), (1, 2)).fit(X, y)
    each = [e.predict_proba(X) for e in m.estimators_]
    assert not np.allclose(each[0], each[1])
    assert np.allclose(m.predict_proba(X), np.mean(each, axis=0))


def test_combined_learner_averages_log_odds_and_seeds_only_the_random_part():
    rng = np.random.default_rng(1)
    X, y = rng.random((80, 3)), pd.Series(rng.integers(0, 2, 80))
    m = Recipe(learner="xgboost+logreg").classifier(y, None, (1, 2, 3)).fit(X, y)
    assert [len(e.estimators_) for e in m.estimators_] == [3, 1]
    z = [np.log(p / (1 - p)) for p in (e.predict_proba(X)[:, 1] for e in m.estimators_)]
    got = m.predict_proba(X)[:, 1]
    assert np.allclose(np.log(got / (1 - got)), np.mean(z, axis=0), atol=1e-5)


# --- selection splits ---------------------------------------------------


def test_rolling_folds_train_only_on_cases_already_closed():
    ts = pd.date_range("2024-01-01", periods=20, freq="D")
    ci = pd.DataFrame({"case_start_ts": ts, "case_end_ts": ts + pd.Timedelta("3D")},
                      index=[f"c{i}" for i in range(20)])
    for (tr, va), b in zip(rolling_origin_folds(ci, ("2024-01-08", "2024-01-12")),
                           pd.to_datetime(["2024-01-08", "2024-01-12"])):
        assert (ci.loc[tr, "case_end_ts"] < b).all() and (ci.loc[va, "case_start_ts"] >= b).all()
        assert len(tr) and len(va) and not set(tr) & set(va)


# --- leakage screen in the pipeline ------------------------------------


def test_screen_stops_a_run_that_feeds_the_model_a_future_date():
    from dataclasses import replace

    from riskradar.adapters.uci_servicenow import SPEC

    n = 40
    t = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), "h")
    raw = pd.DataFrame({"number": [f"i{i}" for i in range(n)], "sys_updated_at": t,
                        "sys_mod_count": 0, "closed_at": t + pd.Timedelta("9D")})
    y = pd.DataFrame({"y": np.arange(n) % 2}, index=raw["number"])
    assert not screen_raw(raw, y, SPEC, raw["number"])["used_by_model"].any()
    with pytest.raises(AssertionError, match="closed_at"):
        screen_raw(raw, y, replace(SPEC, static_cat_cols=("closed_at",)), raw["number"])


# --- comparisons --------------------------------------------------------


def two_models(shared_noise: float, edge: float, n=600, seed=0, own=0.1):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    common = rng.normal(0, shared_noise, n)
    frame = pd.DataFrame({"case_id": [f"c{i}" for i in range(n)], "k": 1, "y": y})
    frame["b"] = y + common + rng.normal(0, own, n)
    frame["a"] = y * (1 + edge) + common + rng.normal(0, own, n)
    return frame


def test_paired_difference_sees_an_edge_that_separate_intervals_miss():
    from riskradar.evaluation import bootstrap_ci, fast_auc

    df = two_models(shared_noise=1.0, edge=0.12)
    lo, hi = bootstrap_ci(df["y"], df["b"], n_boot=300)
    assert lo < fast_auc(df["y"].to_numpy(), df["a"].to_numpy()) < hi
    assert paired_auc_difference(df, "a", "b", n_boot=300).loc[0, "lo"] > 0


def test_paired_difference_of_a_model_with_itself_is_zero():
    d = paired_auc_difference(two_models(1.0, 0.0).assign(a=lambda x: x["b"]), "a", "b", n_boot=50)
    assert (d[["auc_a_minus_b", "lo", "hi"]] == 0).all().all()


def test_prefix_weighted_auc_gives_no_credit_for_knowing_long_cases_breach():
    k = np.repeat([1, 2], 200)
    y = np.r_[np.arange(200) % 10 == 0, np.arange(200) % 10 != 0].astype(int)
    assert prefix_weighted_auc(y, k.astype(float), k) == pytest.approx(0.5)


def test_debiased_error_removes_most_of_what_ece_reports_for_a_perfect_model():
    rng = np.random.default_rng(2)
    ece, fixed = [], []
    for _ in range(40):
        p = rng.random(300)
        y = (rng.random(300) < p).astype(int)
        ece.append(expected_calibration_error(y, p)["ece"])
        fixed.append(debiased_calibration_error(y, p) ** 2)
    assert np.mean(ece) > 0.05
    assert np.mean(fixed) < 0.6 * np.mean(np.square(ece))
    assert np.mean(np.array(fixed) == 0) > 0.2


def test_gru_statistics_come_from_training_cases_only():
    pytest.importorskip("torch")
    from riskradar.torch_seq import PrefixTensors, SeqSpec

    ts = pd.Timestamp("2024-01-01")
    ev = pd.DataFrame({
        "case_id": [f"c{i:03d}" for i in range(80)], "event_idx": 0, "event_ts": ts,
        "_case_start_ts": ts, "activity": ["train"] * 40 + ["test"] * 40,
        "dyn_num__n": [0.0, 2.0] * 20 + [500.0] * 40,
    })
    train = ev["case_id"][:40]
    t = PrefixTensors(ev, SeqSpec(("activity",), ("dyn_num__n",), (), ()), 1, train)
    assert set(t.cat_vocabs["activity"].mapping) == {"train"}
    col = t.num_names.index("dyn_num__n")
    assert t.num[:40, 0, col].mean() == pytest.approx(0, abs=1e-6)
