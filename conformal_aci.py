"""Mondrian Adaptive Conformal Inference (ACI) across 4 Metallurgical Regimes and
Multivariate Page-Hinkley / Population Stability Index (PSI) Concept-Drift Monitor."""

import json
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from advanced_pipeline import (
    ADVANCED_FEATURES,
    compute_next1h_max,
    compute_sustained_floor,
    extract_tcn_blend,
    fit_ensemble,
    load_native_suite_holdout,
    load_native_wf64,
    load_tcn_scores,
    row_indices,
    score_ensemble,
)
from peak_warning import TRAIN_END, VALIDATION_END, build_period
from physics_engine import build_causal_base_matrix, load_full_telemetry, with_fold_priors
from train_peak_warning import labels
from walk_forward import MONTHS, aggregate, fold_periods, lead_labels

REGIMES = ("shutdown_idle", "tap_dip_reheat", "startup_ramp", "active_furnace")


def assign_regime(x_row) -> str:
    """Assign strictly causal metallurgical operating regime from current feature vector."""
    max24 = x_row[ADVANCED_FEATURES.index("max_24h_kwh")]
    latest = x_row[ADVANCED_FEATURES.index("latest_kwh")]
    ramp15 = x_row[ADVANCED_FEATURES.index("ramp_15m_kwh")]
    max4 = x_row[ADVANCED_FEATURES.index("max_4h_kwh")]
    tap_dip = x_row[ADVANCED_FEATURES.index("tap_dip_reignition_score")]
    if max24 < 25.0 and latest < 10.0:
        return "shutdown_idle"
    if tap_dip >= 5.0:
        return "tap_dip_reheat"
    if ramp15 >= 10.0 or (latest < 40.0 and max4 < 50.0):
        return "startup_ramp"
    return "active_furnace"


def compute_psi(ref_vals, cur_vals, bins=10) -> float:
    """Population Stability Index between reference training slice and rolling/holdout window."""
    edges = np.quantile(ref_vals, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    ref_cnt, _ = np.histogram(ref_vals, bins=edges)
    cur_cnt, _ = np.histogram(cur_vals, bins=edges)
    ref_p = np.clip(ref_cnt / max(1, len(ref_vals)), 1e-4, 1.0)
    cur_p = np.clip(cur_cnt / max(1, len(cur_vals)), 1e-4, 1.0)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def detect_drift(ref_X, score_rows, score_X):
    """Causal Page-Hinkley + 7-day rolling PSI across Active kWh, Reactive kVArh, Apparent kVA & PF."""
    idx_latest = ADVANCED_FEATURES.index("latest_kwh")
    idx_lagq = ADVANCED_FEATURES.index("lagging_reactive_kvarh")
    idx_kva = ADVANCED_FEATURES.index("apparent_power_kva")
    idx_pf = ADVANCED_FEATURES.index("lagging_power_factor")

    ref_u = ref_X[:, idx_latest]
    ref_q = ref_X[:, idx_lagq]
    ref_kva = ref_X[:, idx_kva]
    ref_pf = ref_X[:, idx_pf]
    ref_mean = float(ref_u.mean())
    ref_std = float(max(1.0, ref_u.std()))

    ph_sum = 0.0
    ph_min = 0.0
    delta = 0.25 * ref_std
    ph_thresh = 6.0 * ref_std
    drift_events = []

    window = deque(maxlen=672)
    for row, vec in zip(score_rows, score_X, strict=True):
        val = float(vec[idx_latest])
        window.append((val, float(vec[idx_lagq]), float(vec[idx_kva])))
        ph_sum += (ref_mean - val) - delta
        ph_min = min(ph_min, ph_sum)
        if ph_sum - ph_min > ph_thresh and len(window) >= 192:
            drift_events.append({
                "time": row["issue_time"],
                "type": "low_load_shift",
                "ph_stat": round(ph_sum - ph_min, 2),
                "psi_kwh": round(compute_psi(ref_u, np.asarray([w[0] for w in window])), 3),
                "psi_reactive": round(compute_psi(ref_q, np.asarray([w[1] for w in window])), 3),
                "psi_kva": round(compute_psi(ref_kva, np.asarray([w[2] for w in window])), 3),
            })
            ph_sum = 0.0
            ph_min = 0.0

    return {
        "psi_kwh": round(compute_psi(ref_u, score_X[:, idx_latest]), 3),
        "psi_reactive_kvarh": round(compute_psi(ref_q, score_X[:, idx_lagq]), 3),
        "psi_apparent_kva": round(compute_psi(ref_kva, score_X[:, idx_kva]), 3),
        "psi_power_factor": round(compute_psi(ref_pf, score_X[:, idx_pf]), 3),
        "drift_alert_count": len(drift_events),
        "drift_events": drift_events[:10],
    }


def run_mondrian_aci(
    cal_rows,
    cal_X,
    cal_scores,
    score_rows,
    score_X,
    score_scores,
    eligible_events,
    days,
    alpha_target=0.012,
    gamma=None,
    window_size=2400,
):
    """Evaluate strictly causal 4-regime Mondrian ACI with 60-minute delayed outcome release.

    Uses proportional rare-event step sizing (gamma = 0.25 * alpha_target, Gibbs & Candes 2021)
    to eliminate bang-bang threshold shutdown after single false alarms, plus empirical-Bayes
    shrinkage toward the active global null pool for sparse metallurgical regimes.
    """
    if gamma is None:
        gamma = 0.25 * alpha_target

    pools = {r: deque(maxlen=window_size) for r in REGIMES}
    for row, vec, sc in zip(cal_rows, cal_X, cal_scores, strict=True):
        if not row["onset_time"]:
            pools[assign_regime(vec)].append(float(sc))
    global_pool = deque(
        (
            float(sc)
            for row, vec, sc in zip(cal_rows, cal_X, cal_scores, strict=True)
            if (not row["onset_time"]) and assign_regime(vec) != "shutdown_idle"
        ),
        maxlen=window_size,
    )

    reg_mult = {
        "shutdown_idle": 0.0,
        "startup_ramp": 0.90,
        "active_furnace": 1.00,
        "tap_dip_reheat": 1.35,
    }
    target_by_reg = {r: min(0.18, alpha_target * reg_mult[r]) for r in REGIMES}
    alpha_t = dict(target_by_reg)

    pending = deque()
    next_allowed = datetime.min
    alerts = 0
    matched = {}
    alpha_trace = []

    for row, vec, sc in zip(score_rows, score_X, score_scores, strict=True):
        issue_dt = datetime.fromisoformat(row["issue_time"])
        while pending and pending[0][0] <= issue_dt:
            _, reg, pred_alert, is_neg, old_sc = pending.popleft()
            if is_neg and reg != "shutdown_idle":
                pools[reg].append(old_sc)
                global_pool.append(old_sc)
            if reg != "shutdown_idle":
                err = 1.0 if (pred_alert and is_neg) else 0.0
                lo = 0.45 * target_by_reg[reg]
                hi = min(0.20, 2.20 * target_by_reg[reg])
                alpha_t[reg] = float(np.clip(alpha_t[reg] + gamma * (target_by_reg[reg] - err), lo, hi))

        reg = assign_regime(vec)
        g_arr = np.asarray(global_pool, dtype=float)
        p_glob = float((np.sum(g_arr >= sc) + 1.0) / (len(g_arr) + 1.0)) if len(g_arr) else 1.0
        r_pool = pools[reg]
        if len(r_pool) >= 40:
            r_arr = np.asarray(r_pool, dtype=float)
            p_reg = float((np.sum(r_arr >= sc) + 1.0) / (len(r_arr) + 1.0))
            w_reg = min(0.65, len(r_arr) / (len(r_arr) + 250.0))
            p_val = w_reg * p_reg + (1.0 - w_reg) * p_glob
        else:
            p_val = p_glob

        fired = (issue_dt >= next_allowed) and (p_val <= alpha_t[reg]) and (reg != "shutdown_idle")
        if fired:
            alerts += 1
            next_allowed = issue_dt + timedelta(hours=1)
            ev = row["onset_time"]
            if ev and ev not in matched:
                matched[ev] = int((datetime.fromisoformat(ev) - issue_dt).total_seconds() / 60)

        pending.append((issue_dt + timedelta(hours=1), reg, fired, not bool(row["onset_time"]), float(sc)))
        if len(alpha_trace) == 0 or (issue_dt.hour in (0, 12) and issue_dt.minute == 0):
            alpha_trace.append({
                "time": row["issue_time"],
                "regime": reg,
                "alpha_active": round(alpha_t["active_furnace"], 5),
                "alpha_tap_dip": round(alpha_t["tap_dip_reheat"], 5),
                "p_val": round(p_val, 4),
            })

    hits = len(matched)
    return {
        "alpha_target": alpha_target,
        "alerts": alerts,
        "events_detected": hits,
        "event_recall": round(hits / len(eligible_events), 4) if eligible_events else None,
        "alert_precision": round(hits / alerts, 4) if alerts else 0.0,
        "alerts_per_day": round(alerts / days, 4),
        "false_alerts_per_day": round((alerts - hits) / days, 4),
        "lead_minutes": {str(m): list(matched.values()).count(m) for m in (15, 30, 45, 60)},
        "alpha_trace_sample": alpha_trace[:60],
    }


def main():
    times, usage, telemetry = load_full_telemetry()
    t_to_i = {t: idx for idx, t in enumerate(times)}
    base_mat = build_causal_base_matrix(times, usage, telemetry)
    tcn_npz = load_tcn_scores()

    # 1. Walk-Forward 4-Regime Mondrian ACI
    wf_folds = []
    for m in MONTHS:
        tr, cal, sc, thresh = fold_periods(times, usage, m)
        tr_rows, _, _, cal_start = tr
        cal_rows, _, _, sc_start = cal
        sc_rows, sc_ev, _, sc_end = sc
        sc_days = (sc_end - sc_start).days

        cal_start_idx = times.index(cal_start)
        fold_mat = with_fold_priors(base_mat, times, usage, cal_start_idx, thresh)
        sust_floor = compute_sustained_floor(usage, max_idx=cal_start_idx)
        max1h = compute_next1h_max(usage, max_idx=cal_start_idx)

        itr = row_indices(tr_rows, t_to_i)
        ical = row_indices(cal_rows, t_to_i)
        isc = row_indices(sc_rows, t_to_i)
        models = fit_ensemble(
            fold_mat[itr], labels(tr_rows), lead_labels(tr_rows),
            sust_floor[itr], max1h[itr], thresh,
        )
        tcn_cal = extract_tcn_blend(tcn_npz, f"m{m:02d}_cal", thresh)
        tcn_sc = extract_tcn_blend(tcn_npz, f"m{m:02d}_score", thresh)
        nat_cal = load_native_wf64(m, "cal", cal_rows)
        nat_sc = load_native_wf64(m, "score", sc_rows)

        cal_s, _ = score_ensemble(models, fold_mat[ical], thresh, nat_cal, tcn_cal)
        sc_s, _ = score_ensemble(models, fold_mat[isc], thresh, nat_sc, tcn_sc)

        policies = {}
        for tag, alpha_tgt in (("aci_tight_008", 0.008), ("aci_balanced_015", 0.015), ("aci_watch_026", 0.026)):
            policies[tag] = run_mondrian_aci(
                cal_rows, fold_mat[ical], cal_s, sc_rows, fold_mat[isc], sc_s,
                sc_ev, sc_days, alpha_target=alpha_tgt,
            )
        wf_folds.append({
            "month": sc_start.strftime("%Y-%m"),
            "days": sc_days,
            "eligible_events": len(sc_ev),
            "policies": policies,
        })

    # 2. Holdout 4-Regime Mondrian ACI + Multivariate Drift
    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    thresh = float(np.quantile(usage[:tr_end], 0.95, method="inverted_cdf"))
    feat_mat = with_fold_priors(base_mat, times, usage, tr_end, threshold=thresh)
    sust_floor = compute_sustained_floor(usage, max_idx=tr_end)
    max1h = compute_next1h_max(usage, max_idx=tr_end)

    tr_rows, _ = build_period(times, usage, thresh, 0, tr_end)
    va_rows, _ = build_period(times, usage, thresh, tr_end, val_end)
    te_rows, te_ev = build_period(times, usage, thresh, val_end, len(times))
    test_days = (datetime(2019, 1, 1) - VALIDATION_END).days

    itr = row_indices(tr_rows, t_to_i)
    iva = row_indices(va_rows, t_to_i)
    ite = row_indices(te_rows, t_to_i)
    models = fit_ensemble(
        feat_mat[itr], labels(tr_rows), lead_labels(tr_rows),
        sust_floor[itr], max1h[itr], thresh,
    )
    tcn_va = extract_tcn_blend(tcn_npz, "holdout_val", thresh)
    tcn_te = extract_tcn_blend(tcn_npz, "holdout_test", thresh)
    rm_va, _ = load_native_suite_holdout("validation", va_rows)
    rm_te, _ = load_native_suite_holdout("test", te_rows)

    va_s, _ = score_ensemble(models, feat_mat[iva], thresh, rm_va, tcn_va)
    te_s, _ = score_ensemble(models, feat_mat[ite], thresh, rm_te, tcn_te)

    holdout_aci = {
        tag: run_mondrian_aci(
            va_rows, feat_mat[iva], va_s, te_rows, feat_mat[ite], te_s,
            te_ev, test_days, alpha_target=alpha_tgt,
        )
        for tag, alpha_tgt in (("aci_tight_008", 0.008), ("aci_balanced_015", 0.015), ("aci_watch_026", 0.026))
    }
    drift_holdout = detect_drift(feat_mat[itr], te_rows, feat_mat[ite])

    report = {
        "walk_forward_aci": {"folds": wf_folds, "totals": aggregate(wf_folds)},
        "holdout_aci": holdout_aci,
        "holdout_drift_monitor": drift_holdout,
    }
    Path("results/conformal_aci.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Walk-forward ACI totals:", json.dumps(report["walk_forward_aci"]["totals"], indent=2))
    print("Holdout ACI:", json.dumps({
        k: {kk: vv for kk, vv in v.items() if kk != "alpha_trace_sample"}
        for k, v in holdout_aci.items()
    }, indent=2))
    print("Holdout Drift:", json.dumps(drift_holdout, indent=2))


if __name__ == "__main__":
    main()
