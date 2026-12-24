"""Behavioural tests for v6: each one would fail if the property it names were broken."""

import json
from pathlib import Path

import numpy as np
import pytest

from crc_v6 import crc_threshold
from peak_shaving_v6 import best_cap, control, warned_flags
from physics_engine import load_full_telemetry
from prequential_v6 import (
    LABEL_DELAY, alerts, budget_cutoff, calibrate, fixed_share, load_folds, mcnemar, model_confidence_set,
)
from v6_fold_scores import EXPERTS, FOLDS

load = lambda n: json.loads(Path(f"results/{n}.json").read_text(encoding="utf-8"))


def toy(n=600, k=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.01, 0.6, (n, k)), (rng.random(n) < 0.1).astype(float), np.arange(n)


def test_mixture_never_uses_a_label_before_it_is_observable():
    P, y, idx = toy()
    base, _ = fixed_share(P, y, idx, np.ones(3) / 3)
    for t in (50, 300, 580):
        flipped = y.copy()
        flipped[t:] = 1 - flipped[t:]
        out, _ = fixed_share(P, flipped, idx, np.ones(3) / 3)
        assert np.array_equal(out[: t + LABEL_DELAY], base[: t + LABEL_DELAY])
        assert not np.array_equal(out[t + LABEL_DELAY:], base[t + LABEL_DELAY:])


def test_mixture_follows_the_better_expert():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.3).astype(float)
    P = np.column_stack([np.where(y == 1, 0.8, 0.1), np.full(2000, 0.3)])
    _, w = fixed_share(P, y, np.arange(2000), np.ones(2) / 2)
    assert w[0] > 0.95


def test_calibration_of_a_fold_ignores_that_fold_and_later_ones():
    a, b = load_folds(), load_folds()
    for f in FOLDS[3:]:
        b[f]["score"]["y"] = 1 - b[f]["score"]["y"]
    calibrate(a)
    calibrate(b)
    for f in FOLDS[:4]:
        assert np.array_equal(a[f]["score"]["p"], b[f]["score"]["p"])


def test_scored_months_do_not_overlap_and_follow_their_calibration_block():
    folds = load_folds()
    seen = set()
    for f in FOLDS:
        cal, score = folds[f]["cal"]["idx"], folds[f]["score"]["idx"]
        assert cal.max() < score.min()
        assert not seen & set(score.tolist())
        seen |= set(score.tolist())


def test_budget_cutoff_keeps_the_calibration_block_inside_the_budget():
    d = load_folds()["m07"]["cal"]
    s = d["scores"][:, 0]
    for budget in (0.5, 1.46, 3.0):
        assert len(alerts(d, s, budget_cutoff(d, s, budget))[0]) <= round(budget * d["days"])


def test_refractory_rule_and_lead_time():
    b = {"idx": np.arange(10), "lead": np.array([0, 0, 0, 0, 4, 3, 2, 1, 0, 0])}
    issued, caught = alerts(b, np.ones(10), 0.5)
    assert issued == [0, 4, 8]
    assert caught == {8: 60}


def test_mcnemar_matches_a_hand_calculation():
    r = mcnemar(dict.fromkeys(range(12), 15), {0: 15, 1: 15, 12: 15}, range(20))
    assert (r["only_model"], r["only_baseline"]) == (10, 1)
    assert r["p_value"] == pytest.approx(2 * 12 / 2 ** 11, rel=0.05)


def test_model_confidence_set_drops_a_worse_model_and_keeps_equal_ones():
    rng = np.random.default_rng(3)
    kept = 0
    for _ in range(100):
        base = rng.normal(1, 0.1, (200, 1))
        losses = np.hstack([base + rng.normal(0, 0.05, (200, 2)), base + 0.5 + rng.normal(0, 0.05, (200, 1))])
        inside = model_confidence_set(losses, ["a", "b", "bad"], n_boot=1000)["in_set"]
        assert "bad" not in inside
        kept += inside == ["a", "b"]
    assert kept >= 80  # the 10% level allows about 10 false drops in 100


def test_risk_control_threshold_is_the_finite_sample_rule():
    s = np.linspace(0.01, 0.20, 20)
    assert crc_threshold(s, 0.04) is None  # 1/(n+1) = 0.048 is the smallest risk 20 peaks can support
    for alpha in (0.10, 0.25, 0.40):
        lam = crc_threshold(s, alpha)
        assert (np.sum(s < lam) + 1) / 21 <= alpha + 1e-9
        assert (np.sum(s <= lam) + 1) / 21 > alpha


def test_co2_column_is_a_rounded_constant_factor():
    _, usage, tel = load_full_telemetry()
    kwh = np.asarray(usage)
    assert np.mean(np.isclose(np.round(0.458 * kwh / 1000, 2), tel["co2"], atol=1e-6)) > 0.995


def test_controller_physics():
    g = load("grid_v6")
    for name, r in g["scenarios"].items():
        assert r["load_net_energy_error_kwh"] < 1e-3, name
        assert r["inverter_max_mva_utilization"] <= 1.0001, name
        assert r["co2_change_kg"] == pytest.approx(0.458 * r["energy_change_kwh"], abs=0.1), name
        assert all(m >= lim - 0.1 for m, lim in zip(r["monthly_peak_kw"][1], g["perfect_foresight_monthly_peak_kw"], strict=True)), name


def test_cap_controller_is_causal_and_conserves_work():
    rng = np.random.default_rng(5)
    load_kwh = rng.uniform(10, 90, 960)
    load_kwh[500:504] = 130.0
    flags = warned_flags([498], 0, 960)
    assert flags[499:503].all() and flags.sum() == 4
    r = control(load_kwh, 100.0, flags)
    assert r["owed_at_end"] == pytest.approx(0, abs=1e-9)
    assert r["peak"] <= control(load_kwh, 100.0, np.zeros(960, bool))["peak"] < 130.0
    assert r["peak"] >= best_cap(load_kwh) - 1e-3
    short = control(load_kwh[:700], 100.0, flags[:700])  # later load cannot change what was already done
    assert short["peak"] == r["peak"]


def test_warnings_beat_the_same_warnings_on_random_days():
    g = load("peak_shaving_v6")
    s, t = g["summary"], g["day_shift_test"]
    assert g["mean_perfect_foresight_kw"] <= s["perfect_notice"]["mean_monthly_peak_kw"] <= s["rapidminer"]["mean_monthly_peak_kw"]
    assert t["rapidminer"]["cut_kw"] > t["rapidminer"]["shifted_95th_kw"]
    assert all(abs(m[n]["owed_at_end"]) < 1e-6 for m in g["months"].values() for n in s)


def test_reported_results_are_complete_and_on_equal_terms():
    r = load("prequential_v6")
    assert set(EXPERTS) | {"online_mixture", "equal_average", "sudden_rise"} == set(r["models"])
    for m in r["models"].values():
        assert m["events"] == 40
        assert m["caught"] == m["caught_may_oct"] + m["caught_nov_dec"] == sum(f["caught"] for f in m["per_fold"].values())
        assert m["alerts"] == sum(f["alerts"] for f in m["per_fold"].values())
    assert "development" in r["protocol"]["caveat"]


def test_rapidminer_stage_6_ran_and_reports_both_validations():
    r = load("rapidminer_v6")
    assert set(r["models"]) == {"RF", "GBT", "GLM"}
    for m, v in r["models"].items():
        for k in ("blocked_cv", "shuffled_cv", "sep_oct", "nov_dec"):
            assert 0.5 < v[k]["auc"] <= 1.0
        for split in ("validation", "test"):
            p = Path(f"rapidminer/native_suite/rm_v6_{m.lower()}_{split}_scores.csv")
            assert sum(1 for _ in p.open(encoding="utf-8")) > 5000
