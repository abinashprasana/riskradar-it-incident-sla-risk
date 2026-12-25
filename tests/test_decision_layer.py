"""Alarm policies, conformal sets and calibrators on data with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskradar import alarm as al
from riskradar.calibration import estimate_prior_em, fit_all, fit_platt
from riskradar.conformal import adaptive_sets, calibrate, predict_sets


def scored(rows: dict[str, tuple[int, list[float]]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"case_id": c, "k": k, "y": y, "p": p}
         for c, (y, ps) in rows.items() for k, p in enumerate(ps, 1)]
    )


TOY = scored({
    "a": (1, [0.2, 0.9, 0.95]),
    "b": (0, [0.7, 0.1]),
    "c": (1, [0.1]),
    "d": (0, [0.3, 0.3, 0.3]),
})


# --- alarm --------------------------------------------------------------


def test_alarm_fires_once_at_the_first_crossing():
    out = al.first_alarm(TOY, 0.6)
    assert out.loc["a", "fired_k"] == 2 and out.loc["b", "fired_k"] == 1
    assert not out.loc["c", "fired"] and not out.loc["d", "fired"]


def test_cost_matches_the_table_in_the_docstring():
    # a: caught, 1 + 5. b: false alarm, 1. c: missed, 10. d: 0.
    out = al.evaluate_alarm(TOY, 0.6, al.CostModel(1, 10, 0.5))
    assert out["mean_cost"] == pytest.approx(17 / 4)
    assert out["recall"] == 0.5 and out["precision"] == 0.5


def test_always_and_never_are_the_trivial_baselines():
    cost = al.CostModel(1, 10, 0.5)
    base = al.baselines(TOY, cost)
    assert al.evaluate_alarm(TOY, al.NEVER, cost)["mean_cost"] == pytest.approx(base["never_alarm"])
    always = al.evaluate_alarm(TOY, al.ALWAYS, cost)
    assert always["mean_cost"] == pytest.approx(base["always_alarm_at_k1"])
    assert always["mean_alarm_k"] == 1


def test_tuner_declines_to_alarm_when_escalating_cannot_pay():
    """The old grid stopped at 0.98 and was forced to lose money here."""
    sure = scored({"a": (1, [0.99, 1.0]), "b": (0, [1.0])})
    tau, _ = al.optimise_threshold(sure, al.CostModel(10, 10, 0.2))
    assert tau == al.NEVER


def test_delay_waits_for_consecutive_scores():
    assert al.first_alarm(TOY, al.Policy(0.6, delay=2))["fired_k"].dropna().to_dict() == {"a": 3}


def test_late_threshold_applies_from_its_prefix():
    policy = al.Policy(tau=al.NEVER, tau_late=0.25, late_from=3)
    assert al.first_alarm(TOY, policy)["fired_k"].dropna().to_dict() == {"a": 3, "d": 3}


def test_vectorised_tuner_agrees_with_direct_evaluation():
    rng = np.random.default_rng(0)
    df = scored({f"c{i}": (int(rng.random() < 0.4), list(rng.random(rng.integers(1, 6))))
                 for i in range(80)})
    policies = al.flexible_policies(5)[::97]
    cost = al.CostModel(2, 10, 0.7)
    direct = [al.evaluate_alarm(df, p, cost)["mean_cost"] for p in policies]
    assert np.allclose(al.Tuner(df, policies).costs(cost), direct)


def test_useless_scores_are_never_called_actionable():
    rng = np.random.default_rng(1)
    noise = [scored({f"c{i}": (int(rng.random() < 0.3), list(rng.random(3))) for i in range(400)})
             for _ in range(2)]
    by_k = al.decision_value_by_k(*noise, al.CostModel(), n_boot=200)
    assert al.earliest_actionable_k(by_k) is None


# --- conformal ----------------------------------------------------------


def draws(n, breach, rng, sharp=2.0, lean=0.0):
    """Two overlapping classes. `lean` pushes every score up, so the classes are
    not equally easy; without that, a shift in the breach rate is harmless."""
    y = (rng.random(n) < breach).astype(int)
    z = rng.normal(np.where(y == 1, sharp / 2, -sharp / 2))
    return pd.DataFrame({"y": y, "k": 1, "p": 1 / (1 + np.exp(-sharp * z - lean))})


def coverage(sets, y):
    return sets[np.arange(len(y)), np.asarray(y)].mean()


def test_label_conditional_sets_survive_label_shift_and_plain_ones_do_not():
    rng = np.random.default_rng(3)
    calib, test = draws(4000, 0.95, rng, lean=2), draws(20000, 0.10, rng, lean=2)
    plain, label = (
        coverage(predict_sets(test["p"], test["k"],
                              calibrate(calib["p"], calib["y"], calib["k"], 0.1, (), by_label=b)),
                 test["y"])
        for b in (False, True)
    )
    assert plain < 0.80
    assert label > 0.88


def test_too_few_calibration_points_admit_every_label():
    cal = calibrate([0.1, 0.2, 0.3], [0, 0, 0], [1, 1, 1], epsilon=0.05, pool=())
    assert predict_sets([0.01, 0.99], [1, 1], cal).all()


def adaptive_case(close_after: str):
    rng = np.random.default_rng(4)
    calib, test = draws(2000, 0.9, rng, lean=2), draws(6000, 0.1, rng, lean=2)
    test["event_ts"] = pd.date_range("2024-01-01", periods=len(test), freq="min")
    test["case_end_ts"] = test["event_ts"] + pd.Timedelta(close_after)
    return calib, test


def test_adaptive_sets_recover_coverage_once_outcomes_arrive():
    calib, test = adaptive_case("1min")
    late = slice(3000, None)
    fixed = predict_sets(test["p"], test["k"], calibrate(calib["p"], calib["y"], calib["k"], 0.1))
    adapted = adaptive_sets(test, calib, 0.1)
    assert coverage(fixed[late], test["y"][late]) < 0.86
    assert abs(coverage(adapted[late], test["y"][late]) - 0.9) < 0.02


def test_adaptive_sets_cannot_use_an_outcome_before_the_case_closes():
    calib, test = adaptive_case("30D")
    before = adaptive_sets(test, calib, 0.1)
    flipped = adaptive_sets(test.assign(y=1 - test["y"]), calib, 0.1)
    assert (before == flipped).all()


# --- calibration --------------------------------------------------------


def test_em_recovers_a_shifted_prior_from_calibrated_scores():
    rng = np.random.default_rng(5)
    calib, test = draws(20000, 0.6, rng), draws(20000, 0.2, rng)
    out = fit_all(calib["p"].to_numpy(), calib["y"].to_numpy(), test["p"].to_numpy())
    assert out["prior_shift_em"].info["estimated_prior"] == pytest.approx(0.2, abs=0.02)


def test_em_finds_no_shift_where_there_is_none():
    """Fails if the source prior is the label rate and the scores are biased."""
    rng = np.random.default_rng(6)
    a, b = draws(20000, 0.4, rng), draws(20000, 0.4, rng)
    for d in (a, b):
        d["p"] = d["p"] ** 3  # badly miscalibrated, ranking intact
    out = fit_all(a["p"].to_numpy(), a["y"].to_numpy(), b["p"].to_numpy())
    assert out["prior_shift_em"].info["estimated_prior"] == pytest.approx(0.4, abs=0.02)
    assert abs(estimate_prior_em(b["p"].to_numpy(), a["y"].mean()) - 0.4) > 0.05


def test_platt_never_changes_the_ranking():
    d = draws(500, 0.5, np.random.default_rng(7))
    q = fit_platt(d["p"].to_numpy(), d["y"].to_numpy())(d["p"].to_numpy())
    assert (np.argsort(q) == np.argsort(d["p"].to_numpy())).all()
