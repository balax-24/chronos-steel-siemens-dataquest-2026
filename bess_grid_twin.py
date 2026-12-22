"""CHRONOS-STEEL v4: Coupled Industrial Microgrid Digital Twin
- Flexible Auxiliary Mill Load Deferral (Sliding-Window 3-Slot Ratchet-Notch + Valley-Only Interlock)
- Grid-Scale LFP Battery Energy Storage System (BESS: 92% round-trip eff., SoC [15%, 90%], C-rate & cycling)
- 6x20 kVAr Thyristor-Switched Capacitor (TSC) Bank for Inductive PF Correction (zero leading overcomp.)
- IEEE C57.91-2011 Arrhenius Transformer Thermal Hotspot & Insulation Aging Factor (F_AA)
- Multi-Region Parametric Tariff & Carbon Sensitivity Matrix (illustrative, non-contractual!)
"""

import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from advanced_pipeline import (
    extract_tcn_blend,
    load_native_suite_holdout,
    load_tcn_scores,
    row_indices,
    score_ensemble,
    select_tier_cutoff,
)
from dispatch_optimizer import (
    CAP_STEP_KVARH,
    DEFAULT_MAX_REBOUND,
    DEFAULT_MAX_SHED,
    HORIZON,
    count_sustained_events,
    fit_direct_forecasters,
    select_capacitor_steps,
    solve_receding_tube_milp,
)
from peak_warning import TRAIN_END, VALIDATION_END, build_period
from physics_engine import build_causal_base_matrix, load_full_telemetry, with_fold_priors
from train_peak_warning import attach_scores


def ieee_c57_91_aging(s_kva: np.ndarray, rated_kva: float = 600.0, ambient_c: float = 28.0):
    """Simplified IEEE C57.91-2011 transformer thermal hotspot temperature & Arrhenius F_AA aging factor.

    Uses standard ONAN/ONAF thermal exponents (n=0.8 top-oil, m=0.8 winding hot-spot, R=6.0 loss ratio)
    at steady-state 15-min quasi-equilibrium for transparent comparative aging analysis.
    """
    pu = np.maximum(0.0, np.asarray(s_kva, dtype=float) / rated_kva)
    r_loss = 6.0
    d_theta_to = 55.0 * np.power((pu * pu * r_loss + 1.0) / (r_loss + 1.0), 0.8)
    d_theta_hs = 25.0 * np.power(pu, 1.6)
    theta_h = ambient_c + d_theta_to + d_theta_hs
    # Standard IEEE C57.91 Eq. (3): F_AA = exp(15000/383 - 15000/(Theta_H + 273))
    f_aa = np.exp((15000.0 / 383.0) - (15000.0 / (theta_h + 273.0)))
    return theta_h, f_aa


def simulate_coupled_bess_twin(
    times,
    usage,
    telemetry,
    te_rows,
    te_scores,
    cutoff: float,
    t_to_i,
    direct_q85,
    direct_q50,
    direct_reac,
    tcn_q_fan,
    tcn_q_reac,
    start_idx: int,
    stop_idx: int,
    peak_threshold: float,
    s_kva_p95_train: float,
    max_load_shed_kwh: float = 20.0,
    bess_power_kw: float = 50.0,
    bess_energy_kwh: float = 100.0,
    enable_tsc: bool = True,
    enable_load_mpc: bool = True,
    eta_ch: float = 0.96,
    eta_dis: float = 0.96,
    soc_min_frac: float = 0.15,
    soc_max_frac: float = 0.90,
):
    """Strictly causal closed-loop simulation of Coupled Load-Deferral + LFP BESS + 120 kVAr TSC."""
    u_actual = np.asarray(usage, dtype=float)
    qlag_actual = telemetry["lag_q"].copy()
    qlead_actual = telemetry["lead_q"].copy()
    co2_actual = telemetry["co2"].copy()

    u_ctrl = u_actual.copy()
    qlag_ctrl = qlag_actual.copy()
    pos_by_idx = {t_to_i[datetime.fromisoformat(r["issue_time"])]: p for p, r in enumerate(te_rows)}

    max_bess_kwh_slot = bess_power_kw * 0.25  # 15-min slot energy limit
    soc_min = soc_min_frac * bess_energy_kwh
    soc_max = soc_max_frac * bess_energy_kwh
    soc = 0.55 * bess_energy_kwh if bess_energy_kwh > 0 else 0.0
    soc_trace = []

    backlog = 0.0
    watch_until = -1
    ctrl_high_run = 0
    total_load_def = 0.0
    total_load_rep = 0.0
    total_bess_dis = 0.0
    total_bess_ch = 0.0
    total_bess_loss = 0.0
    co2_shifted_kg = 0.0
    cap_steps_cnt = 0
    total_kvarh_comp = 0.0
    episodes = []

    co2_int_causal = np.zeros(len(u_actual), dtype=float)
    for idx in range(start_idx, stop_idx):
        uw = u_actual[max(0, idx - 95):idx + 1]
        cw = co2_actual[max(0, idx - 95):idx + 1]
        co2_int_causal[idx] = float(1000.0 * cw.sum() / max(1.0, uw.sum()))

    decay_prof = np.asarray([1.00, 0.97, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64,
                             0.58, 0.54, 0.50, 0.46, 0.43, 0.40, 0.38, 0.36], dtype=float)
    control_end = stop_idx - 16

    for i in range(start_idx, control_end):
        ctrl_high_run = (ctrl_high_run + 1) if float(u_ctrl[i]) >= peak_threshold else 0
        pos = pos_by_idx.get(i)
        cur_u = float(u_actual[i])
        if pos is not None:
            if float(te_scores[pos]) >= cutoff:
                watch_until = max(watch_until, i + 6)
            if tcn_q_fan is not None:
                kd = direct_q50.shape[1]
                q50_h = tcn_q_fan[pos, :, 1].astype(float).copy()
                q85_h = (0.5 * tcn_q_fan[pos, :, 2] + 0.5 * tcn_q_fan[pos, :, 3]).astype(float).copy()
                q92_h = tcn_q_fan[pos, :, 4].astype(float).copy()
                reac_h = tcn_q_reac[pos].astype(float).copy() if tcn_q_reac is not None else np.resize(direct_reac[pos], HORIZON)
                q50_h[:kd] = 0.5 * direct_q50[pos] + 0.5 * q50_h[:kd]
                q85_h[:kd] = 0.5 * direct_q85[pos] + 0.5 * q85_h[:kd]
                q92_h[:kd] = 0.45 * direct_q85[pos] + 0.55 * q92_h[:kd]
                if tcn_q_reac is not None:
                    reac_h[:kd] = 0.5 * direct_reac[pos] + 0.5 * reac_h[:kd]
            else:
                q50_h = np.resize(direct_q50[pos], HORIZON)
                q85_h = np.resize(direct_q85[pos], HORIZON)
                q92_h = q85_h * 1.05
                reac_h = np.resize(direct_reac[pos], HORIZON)
            if i <= watch_until and (cur_u >= 40.0 or float(q92_h[0]) >= 88.0):
                q92_h[:3] = np.maximum(q92_h[:3], np.maximum(cur_u + 22.0, peak_threshold + 14.0))
        else:
            if cur_u >= peak_threshold - 2.0 and (i <= watch_until + 4 or ctrl_high_run >= 1):
                watch_until = max(watch_until, i + 4)
            yest_h = u_actual[i - 95:i - 95 + HORIZON]
            q50_h = np.maximum(cur_u * decay_prof, 0.4 * cur_u + 0.6 * yest_h)
            q85_h = np.maximum(cur_u * np.minimum(1.03, decay_prof + 0.05), yest_h)
            q92_h = np.maximum(cur_u * np.minimum(1.07, decay_prof + 0.08), q85_h)
            reac_h = 0.65 * float(qlag_actual[i]) + 0.35 * qlag_actual[i - 95:i - 95 + HORIZON]

        # 1. Causal 120 kVAr TSC Capacitor Bank
        if enable_tsc:
            c_steps = select_capacitor_steps(float(q50_h[0]), float(reac_h[0]), target_pf=0.94)
            if c_steps > 0:
                removed = min(float(qlag_ctrl[i + 1]), c_steps * CAP_STEP_KVARH)
                qlag_ctrl[i + 1] -= removed
                total_kvarh_comp += removed
                cap_steps_cnt += 1

        alert_active = (
            ((i <= watch_until) and (float(q92_h[:3].max()) >= peak_threshold - 7.0))
            or (ctrl_high_run >= 2)
            or (cur_u >= peak_threshold + 14.0)
        )
        t_next = times[i + 1]
        in_strike = (t_next.weekday() < 5) and (t_next.hour in (7, 8, 12, 13))
        low_risk = (pos is None) or (float(te_scores[pos]) < 0.45 * cutoff)
        safe_valley = (not in_strike) and low_risk and cur_u < 45.0 and float(q85_h[0]) < 54.0 and float(q92_h[0]) < 66.0

        true_int = (1000.0 * co2_actual[i + 1] / u_actual[i + 1]) if u_actual[i + 1] > 2.0 else co2_int_causal[i]
        d_load = 0.0
        p_dis = 0.0
        p_ch = 0.0

        if enable_load_mpc and alert_active:
            yest_u = u_actual[i - 95:i - 95 + HORIZON]
            yest_c = co2_actual[i - 95:i - 95 + HORIZON]
            co2_proj = np.where(yest_u > 8.0, 1000.0 * yest_c / np.maximum(1.0, yest_u), co2_int_causal[i])
            d_plan, _ = solve_receding_tube_milp(
                upper_tube_kwh=q92_h, valley_ref_kwh=q50_h, co2_intensity_kg_kwh=co2_proj,
                peak_threshold=peak_threshold, backlog_kwh=backlog, alert_active=True,
                max_shed=max_load_shed_kwh, max_rebound=min(DEFAULT_MAX_REBOUND, max_load_shed_kwh),
                prev_high_run=ctrl_high_run,
            )
            d_load = float(d_plan[0])
            if ctrl_high_run >= 2:
                d_load = max(d_load, min(max_load_shed_kwh, max(0.0, float(q92_h[0]) - (peak_threshold - 7.0))))
            if cur_u >= peak_threshold + 14.0:
                d_load = max(d_load, min(max_load_shed_kwh, max(0.0, float(q92_h[0]) - (peak_threshold + 10.0))))
            d_load = min(d_load, max(0.0, float(u_ctrl[i + 1]) - 5.0))
            if d_load > 0.05:
                u_ctrl[i + 1] -= d_load
                backlog += d_load
                total_load_def += d_load
                co2_shifted_kg += d_load * true_int

        # 2. Causal LFP BESS Peak-Shaving Dispatch (takes over residual excess above threshold!)
        if bess_energy_kwh > 0:
            est_next_after_load = float(q92_h[0]) - d_load
            # Dispatch battery on active alert, 2-slot ratchet warning, OR high forecast excursion!
            if alert_active and (est_next_after_load >= peak_threshold - 8.0 or ctrl_high_run >= 1):
                need = max(0.0, est_next_after_load - (peak_threshold - 9.0))
                if ctrl_high_run >= 2:
                    need = max(need, max_bess_kwh_slot)
                avail_grid = max(0.0, (soc - soc_min) * eta_dis)
                p_dis = min(max_bess_kwh_slot, need, avail_grid, max(0.0, float(u_ctrl[i + 1]) - 5.0))
                if p_dis > 0.05:
                    soc_draw = p_dis / eta_dis
                    soc -= soc_draw
                    u_ctrl[i + 1] -= p_dis
                    total_bess_dis += p_dis
                    total_bess_loss += (soc_draw - p_dis)
                    co2_shifted_kg += p_dis * true_int
            elif (not alert_active) and safe_valley and soc < soc_max - 0.1:
                # Recharge LFP battery strictly in deep off-peak valleys (zero rebound!)
                room_soc = (soc_max - soc) / eta_ch
                headroom_kw = max(0.0, 62.0 - float(q85_h[0]))
                p_ch = min(max_bess_kwh_slot * 0.85, room_soc, headroom_kw)
                if p_ch > 0.05:
                    soc_add = p_ch * eta_ch
                    soc += soc_add
                    u_ctrl[i + 1] += p_ch
                    total_bess_ch += p_ch
                    total_bess_loss += (p_ch - soc_add)
                    co2_shifted_kg -= p_ch * true_int

        # 3. Valley-only payback for deferred auxiliary load
        if enable_load_mpc and (not alert_active) and safe_valley and backlog > 1e-6:
            head = max(0.0, 62.0 - float(q85_h[0]) - p_ch)
            pay = min(min(DEFAULT_MAX_REBOUND, max_load_shed_kwh), backlog, head)
            if pay > 0.05:
                u_ctrl[i + 1] += pay
                backlog -= pay
                total_load_rep += pay
                co2_shifted_kg -= pay * true_int

        if d_load + p_dis > 5.0 and ((not episodes) or (i - episodes[-1]["idx"] >= 10)):
            episodes.append({"idx": i, "time": times[i].isoformat(sep=" "), "d_load": round(d_load, 2), "p_dis": round(p_dis, 2)})

        soc_trace.append(soc / max(1e-6, bess_energy_kwh) * 100.0 if bess_energy_kwh > 0 else 0.0)

    # Exact zero-backlog terminal flush for auxiliary load deferral in off-peak Dec 31 tail
    for i in range(control_end, stop_idx - 1):
        if backlog <= 1e-8:
            break
        pay = min(DEFAULT_MAX_REBOUND, backlog, max(0.0, peak_threshold - 25.0 - float(u_ctrl[i + 1])))
        if pay > 0:
            u_ctrl[i + 1] += pay
            backlog -= pay
            total_load_rep += pay
    if backlog > 1e-8:
        u_ctrl[stop_idx - 1] += backlog
        total_load_rep += backlog
        backlog = 0.0

    # Metrics over full holdout window
    u_o = u_actual[start_idx:stop_idx]
    u_c = u_ctrl[start_idx:stop_idx]
    ql_o = qlag_actual[start_idx:stop_idx]
    ql_c = qlag_ctrl[start_idx:stop_idx]
    qle = qlead_actual[start_idx:stop_idx]

    s_o = 4.0 * np.hypot(u_o, ql_o - qle)
    s_c = 4.0 * np.hypot(u_c, ql_c - qle)
    pf_o = np.where(u_o > 1.0, 100.0 * u_o / np.maximum(0.01, np.hypot(u_o, ql_o)), 100.0)
    pf_c = np.where(u_c > 1.0, 100.0 * u_c / np.maximum(0.01, np.hypot(u_c, ql_c)), 100.0)

    th_o, faa_o = ieee_c57_91_aging(s_o, rated_kva=560.0)
    th_c, faa_c = ieee_c57_91_aging(s_c, rated_kva=560.0)
    faa_red_pct = 100.0 * (1.0 - float(faa_c.mean()) / max(1e-9, float(faa_o.mean())))

    orig_peaks = count_sustained_events(u_o, peak_threshold)
    ctrl_peaks = count_sustained_events(u_c, peak_threshold)
    orig_high = int(np.sum(u_o >= peak_threshold))
    ctrl_high = int(np.sum(u_c >= peak_threshold))
    orig_pf_v = int(np.sum((u_o > 20.0) & (pf_o < 90.0)))
    ctrl_pf_v = int(np.sum((u_c > 20.0) & (pf_c < 90.0)))
    orig_kva_ov = int(np.sum(s_o >= s_kva_p95_train))
    ctrl_kva_ov = int(np.sum(s_c >= s_kva_p95_train))

    # Build top episode waveform traces for Command Center & PPTX
    sample_eps = []
    for ep in sorted(episodes, key=lambda e: -float(np.max(u_actual[e["idx"]:e["idx"] + 16])))[:6]:
        k0 = ep["idx"]
        lo = max(start_idx, k0 - 2)
        hi = min(stop_idx, k0 + 18)
        sample_eps.append({
            "issue_time": ep["time"],
            "times": [times[j].strftime("%H:%M") for j in range(lo, hi)],
            "orig_kwh": [round(float(v), 2) for v in u_actual[lo:hi]],
            "ctrl_kwh": [round(float(v), 2) for v in u_ctrl[lo:hi]],
            "orig_kva": [round(float(4.0 * math.hypot(u_actual[j], qlag_actual[j] - qlead_actual[j])), 2) for j in range(lo, hi)],
            "ctrl_kva": [round(float(4.0 * math.hypot(u_ctrl[j], qlag_ctrl[j] - qlead_actual[j])), 2) for j in range(lo, hi)],
            "soc_pct": [round(float(soc_trace[j - start_idx]), 1) for j in range(lo, min(hi, start_idx + len(soc_trace)))],
        })

    eq_cycles = (total_bess_dis / max(1e-6, bess_energy_kwh)) if bess_energy_kwh > 0 else 0.0
    return {
        "bess_power_kw": bess_power_kw,
        "bess_energy_kwh": bess_energy_kwh,
        "load_flex_kw": max_load_shed_kwh * 4.0,
        "tsc_enabled": enable_tsc,
        "original_sustained_peaks": orig_peaks,
        "remaining_sustained_peaks": ctrl_peaks,
        "peaks_prevented": orig_peaks - ctrl_peaks,
        "peak_prevention_pct": round(100.0 * (orig_peaks - ctrl_peaks) / max(1, orig_peaks), 1),
        "original_high_slots": orig_high,
        "remaining_high_slots": ctrl_high,
        "high_slots_eliminated": orig_high - ctrl_high,
        "orig_max_kw": round(float(u_o.max() * 4.0), 2),
        "ctrl_max_kw": round(float(u_c.max() * 4.0), 2),
        "peak_kw_shaved": round(float((u_o.max() - u_c.max()) * 4.0), 2),
        "orig_max_kva": round(float(s_o.max()), 2),
        "ctrl_max_kva": round(float(s_c.max()), 2),
        "peak_kva_shaved": round(float(s_o.max() - s_c.max()), 2),
        "kva_overload_slots_cut": orig_kva_ov - ctrl_kva_ov,
        "orig_pf_violations": orig_pf_v,
        "ctrl_pf_violations": ctrl_pf_v,
        "pf_violations_cut": orig_pf_v - ctrl_pf_v,
        "pf_violation_cut_pct": round(100.0 * (orig_pf_v - ctrl_pf_v) / max(1, orig_pf_v), 2),
        "transformer_peak_hotspot_orig_c": round(float(th_o.max()), 1),
        "transformer_peak_hotspot_ctrl_c": round(float(th_c.max()), 1),
        "transformer_faa_aging_reduction_pct": round(faa_red_pct, 2),
        "load_deferred_kwh": round(total_load_def, 3),
        "load_repaid_kwh": round(total_load_rep, 3),
        "load_net_energy_error_kwh": round(abs(total_load_def - total_load_rep), 6),
        "bess_discharged_kwh": round(total_bess_dis, 2),
        "bess_charged_kwh": round(total_bess_ch, 2),
        "bess_rt_loss_kwh": round(total_bess_loss, 2),
        "bess_equiv_full_cycles": round(eq_cycles, 2),
        "co2_shifted_kg": round(co2_shifted_kg, 2),
        "sample_episodes": sample_eps,
    }


def build_parametric_tariff_matrix(v4_res: dict):
    """Transparent parametric sensitivity across global industrial tariff regimes (NOT claimed site bills!)."""
    kw_cut = v4_res["peak_kw_shaved"]
    kva_cut = v4_res["peak_kva_shaved"]
    pf_cut = v4_res["pf_violations_cut"]
    co2_t_yr = (v4_res["co2_shifted_kg"] / 1000.0) * 6.0  # annualized from 2-mo holdout

    # Per-MW-scaled illustrative factory factor note: raw dataset peak is 629 kW (pilot line)
    regimes = [
        {"region": "India HT Industrial (Illustrative, INR/kVA-mo)", "rate_unit": "₹350–₹550 / kVA-mo",
         "demand_low_yr_usd": round(kva_cut * 4.2 * 12, 0), "demand_high_yr_usd": round(kva_cut * 6.6 * 12, 0),
         "note": "Typical state HT maximum-demand ratchet"},
        {"region": "South Korea KEPCO TOU (Illustrative, $/kW-mo eq.)", "rate_unit": "$6.20–$8.50 / kW-mo",
         "demand_low_yr_usd": round(kw_cut * 6.2 * 12, 0), "demand_high_yr_usd": round(kw_cut * 8.5 * 12, 0),
         "note": "Closest tariff archetype to Gwangyang dataset"},
        {"region": "US / EU Peak Demand (Illustrative, $/kW-mo)", "rate_unit": "$12.00–$22.00 / kW-mo",
         "demand_low_yr_usd": round(kw_cut * 12.0 * 12, 0), "demand_high_yr_usd": round(kw_cut * 22.0 * 12, 0),
         "note": "High-ratchet commercial/industrial grid"},
    ]
    return {
        "disclaimer": "Strictly parametric illustrative sensitivity on a single 629 kW pilot meter — NOT confidential site contract savings.",
        "annualized_co2_shifted_tonnes_ref": round(co2_t_yr, 2),
        "pf_violation_hours_cut_2mo": round(pf_cut * 0.25, 1),
        "regimes": regimes,
        "carbon_price_grid_usd_per_t": [25, 50, 85, 120],
        "carbon_value_yr_usd": [round(co2_t_yr * p, 0) for p in (25, 50, 85, 120)],
    }


def main() -> None:
    times, usage, telemetry = load_full_telemetry()
    t_to_i = {t: i for i, t in enumerate(times)}
    base_mat = build_causal_base_matrix(times, usage, telemetry)
    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    threshold = float(np.quantile(usage[:tr_end], 0.95, method="inverted_cdf"))
    s_kva_p95 = float(np.quantile(telemetry["s_kva"][:tr_end], 0.95, method="inverted_cdf"))
    fm = with_fold_priors(base_mat, times, usage, tr_end, threshold)

    tr_r, _ = build_period(times, usage, threshold, 0, tr_end)
    va_r, va_ev = build_period(times, usage, threshold, tr_end, val_end)
    te_r, _ = build_period(times, usage, threshold, val_end, len(times))
    itr, iva, ite = row_indices(tr_r, t_to_i), row_indices(va_r, t_to_i), row_indices(te_r, t_to_i)

    models = joblib.load("results/advanced_model.joblib")["models"]
    rm_va, _ = load_native_suite_holdout("validation", va_r)
    rm_te, _ = load_native_suite_holdout("test", te_r)
    tcn_npz = load_tcn_scores()
    tcn_va = extract_tcn_blend(tcn_npz, "holdout_val", threshold)
    tcn_te = extract_tcn_blend(tcn_npz, "holdout_test", threshold)
    va_sc, _ = score_ensemble(models, fm[iva], threshold, rm_va, tcn_va)
    te_sc, _ = score_ensemble(models, fm[ite], threshold, rm_te, tcn_te)
    attach_scores(va_r, "c", va_sc)
    val_days = (VALIDATION_END - TRAIN_END).days
    cutoff_t3, _ = select_tier_cutoff(va_r, va_ev, "c", val_days, 1.46)

    q85_m, q50_m, reac_m = fit_direct_forecasters(fm[itr], usage, telemetry["lag_q"], itr)
    dir_q85 = np.column_stack([m.predict(fm[ite]) for m in q85_m])
    dir_q50 = np.column_stack([m.predict(fm[ite]) for m in q50_m])
    dir_reac = np.column_stack([m.predict(fm[ite]) for m in reac_m])
    tcn_qf = tcn_npz["holdout_test_q_fan"] if (tcn_npz is not None and "holdout_test_q_fan" in tcn_npz) else None
    reac_key = next((k for k in ("holdout_test_reac_pred", "holdout_test_q_reac", "holdout_test_reac") if (tcn_npz is not None and k in tcn_npz)), None)
    tcn_qr = tcn_npz[reac_key] if reac_key is not None else None

    common = dict(
        times=times, usage=usage, telemetry=telemetry, te_rows=te_r, te_scores=te_sc,
        cutoff=cutoff_t3, t_to_i=t_to_i, direct_q85=dir_q85, direct_q50=dir_q50,
        direct_reac=dir_reac, tcn_q_fan=tcn_qf, tcn_q_reac=tcn_qr,
        start_idx=val_end, stop_idx=len(times), peak_threshold=threshold, s_kva_p95_train=s_kva_p95,
    )

    scenarios = {
        "uncontrolled_baseline": simulate_coupled_bess_twin(**common, max_load_shed_kwh=0.0, bess_power_kw=0.0, bess_energy_kwh=0.0, enable_tsc=False, enable_load_mpc=False),
        "tsc_capacitor_only": simulate_coupled_bess_twin(**common, max_load_shed_kwh=0.0, bess_power_kw=0.0, bess_energy_kwh=0.0, enable_tsc=True, enable_load_mpc=False),
        "v3_load_mpc_plus_tsc": simulate_coupled_bess_twin(**common, max_load_shed_kwh=DEFAULT_MAX_SHED, bess_power_kw=0.0, bess_energy_kwh=0.0, enable_tsc=True, enable_load_mpc=True),
        "v4_coupled_load_bess_tsc": simulate_coupled_bess_twin(**common, max_load_shed_kwh=DEFAULT_MAX_SHED, bess_power_kw=50.0, bess_energy_kwh=100.0, enable_tsc=True, enable_load_mpc=True),
    }

    bess_sizing = []
    for p_kw, e_kwh in ((0.0, 0.0), (25.0, 50.0), (50.0, 100.0), (75.0, 150.0), (100.0, 200.0)):
        r = simulate_coupled_bess_twin(**common, max_load_shed_kwh=DEFAULT_MAX_SHED, bess_power_kw=p_kw, bess_energy_kwh=e_kwh, enable_tsc=True, enable_load_mpc=True)
        bess_sizing.append({
            "bess_power_kw": p_kw,
            "bess_energy_kwh": e_kwh,
            "peaks_prevented": r["peaks_prevented"],
            "peak_prevention_pct": r["peak_prevention_pct"],
            "high_slots_eliminated": r["high_slots_eliminated"],
            "peak_kw_shaved": r["peak_kw_shaved"],
            "peak_kva_shaved": r["peak_kva_shaved"],
            "transformer_faa_aging_reduction_pct": r["transformer_faa_aging_reduction_pct"],
            "bess_equiv_full_cycles": r["bess_equiv_full_cycles"],
            "co2_shifted_kg": r["co2_shifted_kg"],
        })

    out = {
        "architecture": "CHRONOS-STEEL v4 Coupled Microgrid Digital Twin (Ratchet-Notch Load MPC + LFP BESS + 120 kVAr TSC + IEEE C57.91 Thermal Aging)",
        "rated_transformer_ref_kva": 560.0,
        "scenarios": scenarios,
        "bess_sizing_pareto": bess_sizing,
        "parametric_tariff_sensitivity": build_parametric_tariff_matrix(scenarios["v4_coupled_load_bess_tsc"]),
    }
    Path("results/bess_grid_twin.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("=== COUPLED BESS + LOAD + TSC DIGITAL TWIN COMPARISON ===")
    for k, v in scenarios.items():
        print(f"  {k}: peaks_cut={v['peaks_prevented']}/20 ({v['peak_prevention_pct']}%) "
              f"kw_cut={v['peak_kw_shaved']} kva_cut={v['peak_kva_shaved']} "
              f"pf_cut={v['pf_violation_cut_pct']}% F_AA_red={v['transformer_faa_aging_reduction_pct']}% "
              f"CO2={v['co2_shifted_kg']}kg load_err={v['load_net_energy_error_kwh']}")


if __name__ == "__main__":
    main()
