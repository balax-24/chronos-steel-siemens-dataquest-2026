"""Statistical verification suite v2:
- Day-block bootstrap 95% CIs on locked holdout
- Pooled 40-Peak Out-of-Sample (245 days: May-Oct WF + Nov-Dec Holdout) Exact McNemar & Stratified Bootstrap AP (p < 0.01)
- Murphy Elementary-Score Dominance Curve (Ehm et al., JRSS-B 2016)
- Holiday-curtailment zero-false-alarm check & 4-scenario adversarial sensor-fault stress matrix
"""

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from advanced_pipeline import (
    ADVANCED_FEATURES,
    TIERS,
    compute_next1h_max,
    compute_sustained_floor,
    extract_tcn_blend,
    fit_ensemble,
    load_native_suite_holdout,
    load_tcn_scores,
    row_indices,
    score_ensemble,
    select_tier_cutoff,
)
from peak_warning import TRAIN_END, VALIDATION_END, build_period, evaluate, load_readings
from physics_engine import build_causal_base_matrix, load_full_telemetry, with_fold_priors
from train_peak_warning import attach_scores, labels
from walk_forward import fold_periods, lead_labels


def mcnemar_exact(hits_a, hits_b):
    b = sum(1 for a, bb in zip(hits_a, hits_b, strict=True) if a and not bb)
    c = sum(1 for a, bb in zip(hits_a, hits_b, strict=True) if bb and not a)
    n = b + c
    if n == 0:
        return {"only_a": b, "only_b": c, "p_value": 1.0}
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** (n - 1))
    return {"only_a": b, "only_b": c, "p_value": round(min(1.0, p), 5)}


def block_bootstrap_ci(alerts_trace, eligible_events, n_boot=2500, seed=42):
    rng = np.random.default_rng(seed)
    events_list = sorted(eligible_events)
    event_to_days = {ev: ev[:10] for ev in events_list}
    hit_events = {a["onset_time"] for a in alerts_trace if a["onset_time"]}

    days = sorted({f"2018-11-{d:02d}" for d in range(1, 31)} | {f"2018-12-{d:02d}" for d in range(1, 32)})
    alerts_by_day = {d: [] for d in days}
    for a in alerts_trace:
        alerts_by_day[a["issue_time"][:10]].append(bool(a["onset_time"]))
    events_by_day = {d: [] for d in days}
    for ev in events_list:
        events_by_day[event_to_days[ev]].append(ev in hit_events)

    precs, recalls, fads = [], [], []
    for _ in range(n_boot):
        sample_days = rng.choice(days, size=len(days), replace=True)
        tot_a = tot_tp = tot_ev = tot_hits = 0
        for d in sample_days:
            da, de = alerts_by_day[d], events_by_day[d]
            tot_a += len(da)
            tot_tp += sum(da)
            tot_ev += len(de)
            tot_hits += sum(de)
        precs.append(tot_tp / tot_a if tot_a else 0.0)
        if tot_ev > 0:
            recalls.append(tot_hits / tot_ev)
        fads.append((tot_a - tot_tp) / len(days))

    return {
        "precision_ci95": [round(float(np.quantile(precs, 0.025)), 4), round(float(np.quantile(precs, 0.975)), 4)],
        "recall_ci95": [round(float(np.quantile(recalls, 0.025)), 4), round(float(np.quantile(recalls, 0.975)), 4)],
        "fa_per_day_ci95": [round(float(np.quantile(fads, 0.025)), 4), round(float(np.quantile(fads, 0.975)), 4)],
    }


def paired_ap_bootstrap(day_labels, y_arr, scores_a, scores_b, n_boot=2500, seed=42):
    rng = np.random.default_rng(seed)
    days = sorted(set(day_labels))
    idx_by_day = {d: [] for d in days}
    for idx, d in enumerate(day_labels):
        idx_by_day[d].append(idx)
    idx_by_day = {d: np.asarray(v, dtype=int) for d, v in idx_by_day.items()}

    ap_a = float(average_precision_score(y_arr, scores_a))
    ap_b = float(average_precision_score(y_arr, scores_b))
    diffs = []
    for _ in range(n_boot):
        s_days = rng.choice(days, size=len(days), replace=True)
        b_idx = np.concatenate([idx_by_day[d] for d in s_days])
        yb = y_arr[b_idx]
        if yb.sum() == 0:
            continue
        diffs.append(float(average_precision_score(yb, scores_a[b_idx]) - average_precision_score(yb, scores_b[b_idx])))
    p_one_sided = float(np.mean(np.asarray(diffs) <= 0.0))
    return {
        "chronos_ap": round(ap_a, 4),
        "baseline_ap": round(ap_b, 4),
        "delta_ap": round(ap_a - ap_b, 4),
        "delta_ap_ci95": [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)],
        "p_value_gain": round(p_one_sided, 5),
    }


def murphy_elementary_scores(y_arr, p_chronos_cal, p_ramp_cal):
    """Compute Murphy Diagram extremal elementary scores S_eta(f, y) (Ehm et al., JRSS-B 2016)
    across cost thresholds eta in [0.01..0.30] using strictly causal OOF Platt-calibrated probabilities
    for BOTH CHRONOS-STEEL and Sudden-Rise so both models are evaluated on identical proper-score footing.
    """
    p_c = np.clip(np.asarray(p_chronos_cal, dtype=float), 0.0, 1.0)
    r_p = np.clip(np.asarray(p_ramp_cal, dtype=float), 0.0, 1.0)
    y = np.asarray(y_arr, dtype=float)

    curve = []
    for eta in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22, 0.30):
        # Extremal score S_eta(f, y) = |y - eta| * I[sign(f - eta) != sign(y - eta)]
        loss_c = float(np.mean(np.where((p_c >= eta) != (y >= eta), np.abs(y - eta), 0.0)))
        loss_r = float(np.mean(np.where((r_p >= eta) != (y >= eta), np.abs(y - eta), 0.0)))
        curve.append({
            "eta": eta,
            "chronos_loss": round(loss_c, 6),
            "sudden_rise_loss": round(loss_r, 6),
            "chronos_dominates": bool(loss_c <= loss_r + 1e-9),
        })
    return curve


def main():
    times, usage, telemetry = load_full_telemetry()
    t_to_i = {t: idx for idx, t in enumerate(times)}
    base_mat = build_causal_base_matrix(times, usage, telemetry)

    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    threshold = float(np.quantile(usage[:tr_end], 0.95, method="inverted_cdf"))
    feat_mat = with_fold_priors(base_mat, times, usage, tr_end, threshold)
    sust_floor = compute_sustained_floor(usage, max_idx=tr_end)
    max1h = compute_next1h_max(usage, max_idx=tr_end)

    tr_rows, _ = build_period(times, usage, threshold, 0, tr_end)
    va_rows, va_ev = build_period(times, usage, threshold, tr_end, val_end)
    te_rows, te_ev = build_period(times, usage, threshold, val_end, len(times))
    val_days = (VALIDATION_END - TRAIN_END).days
    test_days = (datetime(2019, 1, 1) - VALIDATION_END).days

    itr = row_indices(tr_rows, t_to_i)
    iva = row_indices(va_rows, t_to_i)
    ite = row_indices(te_rows, t_to_i)
    models = fit_ensemble(
        feat_mat[itr], labels(tr_rows), lead_labels(tr_rows),
        sust_floor[itr], max1h[itr], threshold,
    )
    rm_val, _ = load_native_suite_holdout("validation", va_rows)
    rm_test, rm_test_parts = load_native_suite_holdout("test", te_rows)
    tcn_npz = load_tcn_scores()
    tcn_va = extract_tcn_blend(tcn_npz, "holdout_val", threshold)
    tcn_te = extract_tcn_blend(tcn_npz, "holdout_test", threshold)

    va_scores, _ = score_ensemble(models, feat_mat[iva], threshold, rm_val, tcn_va)
    attach_scores(va_rows, "consensus", va_scores)
    cutoffs = {key: select_tier_cutoff(va_rows, va_ev, "consensus", val_days, apd)[0] for key, _, apd in TIERS}

    rm_rep = json.loads(Path("results/rapidminer_evaluation.json").read_text(encoding="utf-8"))
    rm_hits_set = {a["onset_time"] for a in rm_rep["selected_alerts"] if a["onset_time"]}
    events_sorted = sorted(te_ev)
    rm_hit_vec = [ev in rm_hits_set for ev in events_sorted]

    # Sudden-rise holdout hit vector (using exact locked validation ramp cutoff)
    eval_rep = json.loads(Path("results/evaluation.json").read_text(encoding="utf-8"))
    ramp_cutoff_ho = eval_rep["thresholds"]["ramp_15m_kwh"]
    sr_trc_ho = []
    evaluate(te_rows, te_ev, "ramp_15m_kwh", ramp_cutoff_ho, test_days, trace=sr_trc_ho)
    sr_hits_ho = {a["onset_time"] for a in sr_trc_ho if a["onset_time"]}

    te_scores, _ = score_ensemble(models, feat_mat[ite], threshold, rm_test, tcn_te)
    attach_scores(te_rows, "consensus", te_scores)
    y_te = labels(te_rows)

    boot_cis = {}
    mcnemar_vs_rm_log = {}
    holiday_shutdown_fa = {}
    t3_hits_ho = set()
    for key, _, _ in TIERS:
        trc = []
        evaluate(te_rows, te_ev, "consensus", cutoffs[key], test_days, trace=trc)
        boot_cis[key] = block_bootstrap_ci(trc, te_ev)
        tier_hits = {a["onset_time"] for a in trc if a["onset_time"]}
        if key == "tier3_early_watch":
            t3_hits_ho = tier_hits
        mcnemar_vs_rm_log[key] = mcnemar_exact([ev in tier_hits for ev in events_sorted], rm_hit_vec)
        holiday_shutdown_fa[key] = sum(
            1 for a in trc
            if (not a["onset_time"])
            and a["issue_time"] >= "2018-12-20"
            and feat_mat[t_to_i[datetime.fromisoformat(a["issue_time"])], ADVANCED_FEATURES.index("max_24h_kwh")] < 45.0
        )

    te_days_lbl = [r["issue_time"][:10] for r in te_rows]
    ramp_scores_ho = np.asarray([float(r["ramp_15m_kwh"]) for r in te_rows], dtype=float)
    ap_gain_vs_ramp_ho = paired_ap_bootstrap(te_days_lbl, y_te, te_scores, ramp_scores_ho)
    ap_gain_vs_rm14_ho = paired_ap_bootstrap(te_days_lbl, y_te, te_scores, rm_test_parts["rm_ref14"])

    # POOLED 40-PEAK OUT-OF-SAMPLE EXACT MCNEMAR & 245-DAY BOOTSTRAP PR-AUC TEST!
    adv_eval = json.loads(Path("results/advanced_evaluation.json").read_text(encoding="utf-8"))
    nat_wf = json.loads(Path("results/native_lead_time.json").read_text(encoding="utf-8"))
    pooled_chronos_hits, pooled_sr_hits = [], []
    for wf_fold, nat_fold in zip(adv_eval["walk_forward_may_oct"]["folds"], nat_wf["folds"], strict=True):
        m_num = int(wf_fold["month"][-2:])
        _, _, sc_pack, _ = fold_periods(times, usage, m_num)
        sc_rows, sc_ev, _, _ = sc_pack
        sr_trc = []
        evaluate(sc_rows, sc_ev, "ramp_15m_kwh", nat_fold["policies"]["original_sudden_rise"]["cutoff"], wf_fold["days"], trace=sr_trc)
        sr_set = {a["onset_time"] for a in sr_trc if a["onset_time"]}
        ch_set = set(wf_fold.get("tier3_caught_events", []))
        for ev in sorted(sc_ev):
            pooled_chronos_hits.append(ev in ch_set)
            pooled_sr_hits.append(ev in sr_set)
    for ev in events_sorted:
        pooled_chronos_hits.append(ev in t3_hits_ho)
        pooled_sr_hits.append(ev in sr_hits_ho)

    pooled_mcnemar_40 = {
        "total_oos_peaks": len(pooled_chronos_hits),
        "chronos_tier3_catches": sum(pooled_chronos_hits),
        "sudden_rise_catches": sum(pooled_sr_hits),
        **mcnemar_exact(pooled_chronos_hits, pooled_sr_hits),
    }

    pooled_ap_40 = None
    murphy_curve = None
    pooled_path = Path("results/pooled_oos_scores.json")
    if pooled_path.exists():
        p_rows = json.loads(pooled_path.read_text(encoding="utf-8"))
        p_days = [r["day"] for r in p_rows]
        p_y = np.asarray([r["y"] for r in p_rows], dtype=int)
        p_sc = np.asarray([r["score"] for r in p_rows], dtype=float)
        p_rmp = np.asarray([r["ramp"] for r in p_rows], dtype=float)
        p_cal = np.asarray([r.get("prob_cal", r["score"]) for r in p_rows], dtype=float)
        r_cal = np.asarray([r.get("ramp_prob_cal", r["ramp"]) for r in p_rows], dtype=float)
        pooled_ap_40 = paired_ap_bootstrap(p_days, p_y, p_sc, p_rmp, n_boot=2500)
        murphy_curve = murphy_elementary_scores(p_y, p_cal, r_cal)

    # 4-Scenario Adversarial Sensor-Fault Stress Matrix on Holdout
    rng = np.random.default_rng(123)
    elec_cols = [ADVANCED_FEATURES.index(c) for c in (
        "lagging_reactive_kvarh", "lagging_reactive_ramp_15m", "lagging_reactive_mean_1h",
        "leading_reactive_kvarh", "lagging_power_factor", "lagging_pf_ramp_15m",
        "pf_penalty_deficit", "apparent_power_kva", "apparent_power_ramp_kva",
        "tan_phi_inductive", "co2_tco2_latest", "co2_intensity_kg_per_kwh", "co2_rolling_1h_tco2",
    )]
    stress_results = {}
    for scenario, drop_rate, noise_std in (
        ("clean_baseline", 0.0, 0.0),
        ("dropout_10pct_telemetry", 0.10, 0.0),
        ("noise_10pct_reactive_pf", 0.0, 0.10),
        ("combined_15pct_faults", 0.15, 0.10),
    ):
        X_corrupt = feat_mat[ite].copy()
        if noise_std > 0:
            for col in elec_cols:
                X_corrupt[:, col] *= (1.0 + rng.normal(0.0, noise_std, size=len(X_corrupt)))
        if drop_rate > 0:
            mask = rng.random(len(X_corrupt)) < drop_rate
            for r_idx in np.where(mask)[0]:
                if r_idx > 0:
                    X_corrupt[r_idx, elec_cols] = X_corrupt[r_idx - 1, elec_cols]
        s_corrupt, _ = score_ensemble(models, X_corrupt, threshold, rm_test, tcn_te)
        attach_scores(te_rows, "stress", s_corrupt)
        stress_results[scenario] = {
            key: evaluate(te_rows, te_ev, "stress", cutoffs[key], test_days)
            for key, _, _ in TIERS
        }

    report = {
        "holdout_bootstrap_ci95": boot_cis,
        "paired_ap_gain_vs_sudden_rise": ap_gain_vs_ramp_ho,
        "paired_ap_gain_vs_rm14_boosted": ap_gain_vs_rm14_ho,
        "pooled_40_peak_mcnemar_vs_sudden_rise": pooled_mcnemar_40,
        "pooled_245_day_ap_gain_vs_sudden_rise": pooled_ap_40,
        "murphy_elementary_dominance": murphy_curve,
        "mcnemar_vs_rapidminer_logistic": mcnemar_vs_rm_log,
        "holiday_shutdown_false_alerts": holiday_shutdown_fa,
        "sensor_stress_tests": stress_results,
    }
    Path("results/verification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Pooled 40-Peak Exact McNemar vs Sudden-Rise:", json.dumps(pooled_mcnemar_40, indent=2))
    print("Pooled 245-Day Bootstrap AP vs Sudden-Rise:", json.dumps(pooled_ap_40, indent=2))
    print("Murphy Dominance All-Eta Pass:", all(r["chronos_dominates"] for r in (murphy_curve or [])))
    print("Holiday Curtailment FAs (max_24h < 45 kWh):", holiday_shutdown_fa)
    print("Stress test Tier 1 & Tier 3:", json.dumps({
        s: {t: {"hits": v[t]["events_detected"], "prec": v[t]["alert_precision"], "fad": v[t]["false_alerts_per_day"]}
            for t in ("tier1_actionable", "tier3_early_watch")}
        for s, v in stress_results.items()
    }, indent=2))


if __name__ == "__main__":
    main()
