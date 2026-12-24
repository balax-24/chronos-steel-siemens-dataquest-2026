"""Data, leakage, RapidMiner-output and component tests for the parts v6 builds on. v6 results are tested in test_v6.py."""

import csv
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dispatch_optimizer import select_capacitor_steps, solve_dispatch_milp
from peak_warning import INTERVAL, TRAIN_END, load_readings
from physics_engine import (
    PHYSICS_FEATURES,
    build_causal_base_matrix,
    fit_prior_tables,
    load_full_telemetry,
)


def test_timeline_continuity():
    times, usage = load_readings()
    assert len(times) == 35040
    assert all(b - a == INTERVAL for a, b in zip(times, times[1:]))
    assert min(usage) >= 0.0


def test_adversarial_zero_future_leakage_72_features():
    """Mutate ALL readings strictly after timestamp `t` and prove 72-feature vector at `t` is unchanged."""
    times, usage, telemetry = load_full_telemetry()
    orig_base = build_causal_base_matrix(times, usage, telemetry)
    assert orig_base.shape == (35040, 72)
    assert len(PHYSICS_FEATURES) == 72

    rng = np.random.default_rng(2026)
    for idx in (1200, 15000, 29500):
        u_mut = list(usage)
        tel_mut = {k: v.copy() for k, v in telemetry.items()}
        n_fut = len(u_mut) - (idx + 1)
        u_mut[idx + 1:] = rng.uniform(0.0, 500.0, size=n_fut).tolist()
        for k in ("lag_q", "lead_q", "lag_pf", "lead_pf", "co2", "s_kva"):
            tel_mut[k][idx + 1:] = rng.uniform(0.0, 500.0, size=n_fut)
        mut_base = build_causal_base_matrix(times, tuple(u_mut), tel_mut)
        max_diff = float(np.max(np.abs(orig_base[idx] - mut_base[idx])))
        assert max_diff == 0.0, f"Future leakage detected at idx={idx}: max_diff={max_diff}"


def test_fold_prior_strict_isolation():
    times, usage, _ = load_full_telemetry()
    tr_stop = times.index(TRAIN_END)
    thresh = float(np.quantile(usage[:tr_stop], 0.95, method="inverted_cdf"))
    orig = fit_prior_tables(times, usage, tr_stop, thresh)

    u_mut = list(usage)
    u_mut[tr_stop:] = [999.0] * (len(u_mut) - tr_stop)
    mut = fit_prior_tables(times, tuple(u_mut), tr_stop, thresh)
    for k in ("p_sust", "p_trans", "odds"):
        assert float(np.max(np.abs(orig[k] - mut[k]))) == 0.0


def test_rapidminer_xml_and_no_cross_label_leakage():
    for path in (
        "rapidminer/peak_warning.rmp",
        "rapidminer/lead_time/lead_time.rmp",
        "rapidminer/advanced_peak_warning.rmp",
        "rapidminer/native_suite/00_pure_rapidminer_end_to_end.rmp",
        "rapidminer/native_suite/01_native_prep_and_audit.rmp",
        "rapidminer/native_suite/02_native_multi_family_automodel.rmp",
        "rapidminer/native_suite/03_native_ensemble_scoring.rmp",
        "rapidminer/walk_forward_64/walk_forward_64.rmp",
    ):
        ET.parse(path)

    with open("rapidminer/advanced_inputs/binary_train.csv", encoding="utf-8") as f:
        bin_cols = next(csv.reader(f))
        assert "onset_at" not in bin_cols and "peak_within_hour" in bin_cols and "row_id" in bin_cols
    with open("rapidminer/advanced_inputs/multiclass_train.csv", encoding="utf-8") as f:
        mc_cols = next(csv.reader(f))
        assert "peak_within_hour" not in mc_cols and "onset_at" in mc_cols and "row_id" in mc_cols


def test_native_rapidminer_executed_outputs():
    with open("rapidminer/native_suite/audited_raw_telemetry.csv", encoding="utf-8-sig") as f:
        hdr = next(csv.reader(f))
        for col in ("apparent_power_kva", "reactive_active_ratio", "pf_penalty_deficit", "specific_co2_kg_per_kwh"):
            assert col in hdr

    for fam in ("rm_logistic", "rm_gbt_binary", "rm_deep_learning", "rm_random_forest", "rm_gbt_5class_lead"):
        for sp in ("validation", "test"):
            p = Path(f"rapidminer/native_suite/{fam}_{sp}_scores.csv")
            assert p.exists() and p.stat().st_size > 100000

    with open("rapidminer/native_suite/native_tiered_test.csv", encoding="utf-8-sig") as f:
        hdr = next(csv.reader(f))
        assert "native_consensus_score" in hdr and "native_isa_tier" in hdr

    assert len(list(Path("rapidminer/walk_forward_64").glob("*_scores.csv"))) == 24


def test_pure_zero_python_rapidminer_e2e():
    """Verify the 100% pure RapidMiner workflow executed cleanly from raw CSV with strong holdout recall."""
    rep = json.loads(Path("results/pure_rapidminer_e2e.json").read_text(encoding="utf-8"))
    assert rep["pure_rapidminer_consensus"]["tier3_holdout"]["events_detected"] >= 12
    assert rep["models"]["pure_rm_gbt"]["matched_test_rows"] >= 5600
    assert rep["models"]["pure_rm_rf"]["matched_test_rows"] >= 5600


def test_chronos_steel_net_v2_non_crossing_quantiles():
    tcn = json.loads(Path("results/tcn_summary.json").read_text(encoding="utf-8"))
    assert tcn["seq_len"] == 96
    assert tcn["in_channels"] == 16
    assert tcn["horizons_steps"] == 16
    assert tcn["monotonic_non_crossing_verified"] is True

    npz = np.load("results/tcn_predictions.npz")
    for key in ("holdout_val_q_fan", "holdout_test_q_fan"):
        q = npz[key]
        assert q.shape[1:] == (16, 5)
        assert bool(np.all(np.diff(q, axis=-1) >= -1e-4)), f"Quantile crossing found in {key}"


def test_milp_energy_conservation_and_causality():
    forecast = np.array([75, 92, 118, 121, 115, 95, 82, 70, 62, 58, 55, 52, 50, 48, 45, 44], dtype=float)
    d, r = solve_dispatch_milp(forecast, peak_threshold=102.02)
    assert abs(float(d.sum() - r.sum())) < 0.1
    assert np.all(np.cumsum(d - r) >= -1e-3)
    assert np.all(r[:4] == 0.0)
    assert float(d.sum()) > 10.0


def test_capacitor_bank_no_overcompensation():
    assert select_capacitor_steps(pred_u_kwh=4.0, pred_qlag_kvarh=3.0) == 0
    assert select_capacitor_steps(pred_u_kwh=100.0, pred_qlag_kvarh=2.0) == 0
    steps = select_capacitor_steps(pred_u_kwh=110.0, pred_qlag_kvarh=60.0)
    assert 1 <= steps <= 6 and steps * 5.0 <= 60.0


def test_live_scorer(tmp_path):
    sample_csv = tmp_path / "live_120.csv"
    with open("data/Steel_industry_data.csv", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        fieldnames = reader.fieldnames
        chron_rows = sorted(
            [next(reader) for _ in range(192)],
            key=lambda r: datetime.strptime(r["date"], "%d/%m/%Y %H:%M"),
        )[:120]
    with sample_csv.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(chron_rows)
    res = subprocess.run(
        [sys.executable, "score_latest.py", str(sample_csv), "--advanced"],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(res.stdout)
    assert "apparent_power_kva" in payload and "state" in payload


def test_rapidminer_v4_master_automl_and_weights():
    ET.parse("rapidminer/native_suite/04_v4_master_automl_pipeline.rmp")
    rm4 = json.loads(Path("results/rapidminer_v4_summary.json").read_text(encoding="utf-8"))
    assert len(rm4["top_15_information_gain_features"]) == 15
    assert rm4["top_15_information_gain_features"][0]["weight"] > 0.5
    for fname in rm4["outputs"]:
        p = Path("rapidminer/native_suite") / fname
        assert p.exists() and p.stat().st_size > 1000


def test_patch_furnace_transformer_v4_non_crossing():
    pat = json.loads(Path("results/patch_transformer_summary.json").read_text(encoding="utf-8"))
    assert pat["monotonic_non_crossing_verified"] is True
    assert pat["patch_tokens"] == 30
    npz = np.load("results/patch_transformer_predictions.npz")
    for key in ("holdout_val_q_fan", "holdout_test_q_fan"):
        q = npz[key]
        assert q.shape[1:] == (16, 5)
        assert bool(np.all(np.diff(q, axis=-1) >= -1e-4)), f"Crossing in {key}"


def test_hmm_forward_only_strict_causality():
    """Verify forward-filtered 5-state HMM + shoulder-dip + Sat-arming have EXACTLY 0.0 future leakage."""
    from hmm_metallurgy import _extract_obs, build_v5_extra_features, fit_hmm_diagonal
    times, usage, telemetry = load_full_telemetry()
    tr_end = times.index(TRAIN_END)
    obs = _extract_obs(np.asarray(usage, dtype=float), telemetry)
    params = fit_hmm_diagonal(obs[:tr_end], n_states=5, n_iter=6, seed=42)
    orig = build_v5_extra_features(times, usage, telemetry, params)
    assert orig.shape == (35040, 8)
    rng = np.random.default_rng(77)
    idx = 29800
    u_mut = list(usage)
    tel_mut = {k: v.copy() for k, v in telemetry.items()}
    u_mut[idx + 1:] = rng.uniform(0.0, 250.0, size=len(u_mut) - idx - 1).tolist()
    tel_mut["lag_q"][idx + 1:] = rng.uniform(0.0, 120.0, size=len(u_mut) - idx - 1)
    tel_mut["lag_pf"][idx + 1:] = rng.uniform(40.0, 100.0, size=len(u_mut) - idx - 1)
    mut = build_v5_extra_features(times, tuple(u_mut), tel_mut, params)
    assert float(np.max(np.abs(orig[idx] - mut[idx]))) == 0.0


def test_rapidminer_stage5_unsupervised_and_anomalies():
    ET.parse("rapidminer/native_suite/05_v5_unsupervised_regime_anomaly.rmp")
    r5 = json.loads(Path("results/rapidminer_v5_unsupervised.json").read_text(encoding="utf-8"))
    assert r5["total_rows"] == 35040
    assert len(r5["cluster_counts"]) == 5
    assert r5["anomaly_counts"].get("true", 0) == 80


def test_ssm_v5_non_crossing_quantiles():
    s = json.loads(Path("results/ssm_v5_summary.json").read_text(encoding="utf-8"))
    assert s["monotonic_non_crossing_verified"] is True
    assert s["test_next15_q50_mae_kwh"] < 6.8
    npz = np.load("results/ssm_v5_predictions.npz")
    for k in ("holdout_val_q_fan", "holdout_test_q_fan"):
        assert bool(np.all(np.diff(npz[k], axis=-1) >= -1e-4))
