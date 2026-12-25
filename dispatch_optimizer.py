"""Load deferral as a mixed-integer program, and capacitor switching (v2), kept because later simulation modules build on it.

Current controller results come from `peak_shaving_v6.py`.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.ensemble import HistGradientBoostingRegressor

from advanced_pipeline import (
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
from peak_warning import TRAIN_END, VALIDATION_END, build_period
from physics_engine import build_causal_base_matrix, load_full_telemetry, with_fold_priors
from train_peak_warning import attach_scores, labels
from walk_forward import lead_labels

HORIZON = 16              # 4-hour receding MPC horizon (16 x 15-min slots)
NOTCH_WIN = 6             # Active 90-minute sliding ratchet-notch window (slots 0..5)
DEFAULT_MAX_SHED = 20.0   # 20 kWh/slot = 80 kW flexible auxiliary mill load (~12.7% of 629 kW peak)
DEFAULT_MAX_REBOUND = 14.0
MAX_BUFFER_MULT = 7.0
CAP_STEP_KVARH = 5.0      # 5 kVArh/slot = 20 kVAr per TSC capacitor step
MAX_CAP_STEPS = 6         # 6 x 20 kVAr = 120 kVAr detuned capacitor bank


def solve_receding_tube_milp(
    upper_tube_kwh: np.ndarray,
    valley_ref_kwh: np.ndarray,
    co2_intensity_kg_kwh: np.ndarray,
    peak_threshold: float,
    backlog_kwh: float,
    alert_active: bool,
    max_shed: float = DEFAULT_MAX_SHED,
    max_rebound: float = DEFAULT_MAX_REBOUND,
    prev_high_run: int = 0,
):
    """Solve Sliding-Window 3-Slot Ratchet-Notch Conformal Tube-MPC MILP (strictly causal at `t`).

    Decision vector (length 4*H + 1 + N_nu + N_w):
      d[0..H-1]        : discretionary load deferred at t+1+k (kWh)
      r[0..H-1]        : deferred backlog paid back at t+1+k (kWh)
      z[0..H-1]        : binary shed-vs-payback mode indicator
      e[0..H-1]        : continuous excess above safety threshold
      e_max            : worst-case horizon excess
      nu[0..N_nu-1]    : binary 3-slot ratchet-notch selector (1 => pull slot k strictly below thresh-delta!)
      w[0..N_w-1]      : soft slack if a 3-slot window cannot physically be notched
    """
    H = len(upper_tube_kwh)
    N_nu = min(NOTCH_WIN, H)
    N_w = max(0, N_nu - 2)
    max_buf = max(backlog_kwh + 1e-3, MAX_BUFFER_MULT * max_shed)
    eff_shed = max_shed if alert_active else 0.0

    off_d = 0
    off_r = H
    off_z = 2 * H
    off_e = 3 * H
    off_emax = 4 * H
    off_nu = 4 * H + 1
    off_w = off_nu + N_nu
    n_vars = off_w + N_w

    valley_penalty = np.maximum(0.0, valley_ref_kwh - 35.0) / 20.0
    near_thresh_penalty = np.where(upper_tube_kwh >= 72.0, 25.0, 0.0)
    co2_norm = np.clip(co2_intensity_kg_kwh / 0.50, 0.5, 2.0)

    c = np.zeros(n_vars)
    c[off_d:off_r] = 0.06 + np.linspace(0.0, 0.05, H)
    c[off_r:off_z] = 0.04 * co2_norm + 1.6 * valley_penalty + near_thresh_penalty
    c[off_z:off_e] = 0.14
    c[off_e:off_emax] = 16.0
    c[off_emax] = 28.0
    # Slight preference to notch earlier/minimum-effort slots; massive penalty on unbroken 3-slot ratchets!
    c[off_nu:off_w] = 0.20
    if N_w > 0:
        c[off_w:n_vars] = 220.0

    integrality = np.zeros(n_vars, dtype=int)
    if alert_active:
        integrality[off_z:off_z + N_nu] = 1
        integrality[off_nu:off_w] = 1

    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    ub[off_d:off_r] = eff_shed
    rebound_cap = np.where(upper_tube_kwh < 74.0, max_rebound, 0.0)
    if alert_active:
        rebound_cap[:4] = 0.0
    if float(rebound_cap.sum()) < backlog_kwh:
        tail_idx = np.argsort(upper_tube_kwh)[:max(4, int(np.ceil(backlog_kwh / max(1.0, max_rebound))) + 1)]
        rebound_cap[tail_idx] = max_rebound
    ub[off_r:off_z] = rebound_cap
    ub[off_z:off_e] = 1.0 if alert_active else 0.0
    ub[off_nu:off_w] = 1.0 if alert_active else 0.0

    rows_A, rows_lb, rows_ub = [], [], []

    # 1. Exact energy conservation over horizon: backlog + sum(d) - sum(r) == target_end_backlog (0)
    max_repayable = float(ub[off_r:off_z].sum())
    target_end_backlog = max(0.0, backlog_kwh - max_repayable + 1e-4)
    row_term = np.zeros(n_vars)
    row_term[off_d:off_r] = 1.0
    row_term[off_r:off_z] = -1.0
    rows_A.append(row_term)
    rows_lb.append(-backlog_kwh)
    rows_ub.append(target_end_backlog - backlog_kwh + 0.05)

    # 2. Causal cumulative backlog buffer bounds
    for k in range(H):
        rk = np.zeros(n_vars)
        rk[off_d:off_d + k + 1] = 1.0
        rk[off_r:off_r + k + 1] = -1.0
        rows_A.append(rk)
        rows_lb.append(-backlog_kwh)
        rows_ub.append(max_buf - backlog_kwh)

    # 3. Shed/payback complementarity
    for k in range(H):
        if eff_shed > 0:
            r1 = np.zeros(n_vars)
            r1[off_d + k] = 1.0
            r1[off_z + k] = -eff_shed
            rows_A.append(r1)
            rows_lb.append(-np.inf)
            rows_ub.append(0.0)
        r2 = np.zeros(n_vars)
        r2[off_r + k] = 1.0
        r2[off_z + k] = max_rebound
        rows_A.append(r2)
        rows_lb.append(-np.inf)
        rows_ub.append(max_rebound)

    # 4. Continuous peak-shaving tube constraints
    safety_thresh = float(peak_threshold) - 6.0
    for k in range(H):
        rhs = float(upper_tube_kwh[k]) - safety_thresh
        re = np.zeros(n_vars)
        re[off_d + k] = 1.0
        re[off_r + k] = -1.0
        re[off_e + k] = 1.0
        rows_A.append(re)
        rows_lb.append(rhs)
        rows_ub.append(np.inf)

        rm = np.zeros(n_vars)
        rm[off_d + k] = 1.0
        rm[off_r + k] = -1.0
        rm[off_emax] = 1.0
        rows_A.append(rm)
        rows_lb.append(rhs)
        rows_ub.append(np.inf)

    # 5. NOVEL SLIDING-WINDOW 3-SLOT RATCHET-NOTCH CONSTRAINTS!
    #    Every sliding 3-slot window {j, j+1, j+2} threatening threshold MUST notch at least 1 slot
    #    strictly below (peak_threshold - 7.5 kWh), pulling the minimum-effort slot first!
    if alert_active and N_w > 0:
        big_M = 140.0
        notch_target = float(peak_threshold) - 7.5
        for k in range(N_nu):
            # If nu_k == 1 => upper_tube[k] - d_k + r_k <= notch_target  <=>  d_k - r_k - M*nu_k >= upper_tube[k] - notch_target - M
            rn = np.zeros(n_vars)
            rn[off_d + k] = 1.0
            rn[off_r + k] = -1.0
            rn[off_nu + k] = -big_M
            rows_A.append(rn)
            rows_lb.append(float(upper_tube_kwh[k]) - notch_target - big_M)
            rows_ub.append(np.inf)

        # If previous 2 observed slots were ALREADY >= threshold (`prev_high_run >= 2`),
        # slot k=0 MUST be notched immediately (`nu_0 + w_0 >= 1`) to stop the 3rd consecutive high slot!
        if prev_high_run >= 2:
            r_imm = np.zeros(n_vars)
            r_imm[off_nu] = 1.0
            r_imm[off_w] = 1.0
            rows_A.append(r_imm)
            rows_lb.append(1.0)
            rows_ub.append(np.inf)
        elif prev_high_run == 1:
            # 1 observed high slot already occurred => notch slot 0 or slot 1!
            r_imm2 = np.zeros(n_vars)
            r_imm2[off_nu] = 1.0
            r_imm2[off_nu + 1] = 1.0
            r_imm2[off_w] = 1.0
            rows_A.append(r_imm2)
            rows_lb.append(1.0)
            rows_ub.append(np.inf)

        for j in range(N_w):
            if float(upper_tube_kwh[j:j + 3].min()) >= peak_threshold - 10.0:
                rw = np.zeros(n_vars)
                rw[off_nu + j:off_nu + j + 3] = 1.0
                rw[off_w + j] = 1.0
                rows_A.append(rw)
                rows_lb.append(1.0)
                rows_ub.append(np.inf)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.asarray(rows_A), rows_lb, rows_ub),
    )
    if not res.success:
        d0 = min(eff_shed, max(0.0, float(upper_tube_kwh[0]) - safety_thresh)) if alert_active else 0.0
        r0 = (
            min(max_rebound, backlog_kwh, max(0.0, 72.0 - float(upper_tube_kwh[0])))
            if (not alert_active and backlog_kwh > 0)
            else 0.0
        )
        d_vec, r_vec = np.zeros(H), np.zeros(H)
        d_vec[0], r_vec[0] = d0, r0
        return d_vec, r_vec

    return np.round(res.x[off_d:off_r], 4), np.round(res.x[off_r:off_z], 4)


def select_capacitor_steps(pred_u_kwh: float, pred_qlag_kvarh: float, target_pf: float = 0.94) -> int:
    if pred_u_kwh < 18.0 or pred_qlag_kvarh < CAP_STEP_KVARH:
        return 0
    tan_target = float(np.tan(np.arccos(target_pf)))
    q_desired_max = pred_u_kwh * tan_target
    q_to_remove = max(0.0, pred_qlag_kvarh - q_desired_max)
    safe_cap = max(0.0, 0.92 * pred_qlag_kvarh)
    steps = int(min(MAX_CAP_STEPS, np.floor(min(q_to_remove, safe_cap) / CAP_STEP_KVARH + 0.35)))
    return max(0, steps)


def fit_direct_forecasters(X_tr, usage, lag_q, itr_valid, horizon=HORIZON):
    u = np.asarray(usage, dtype=float)
    q = np.asarray(lag_q, dtype=float)
    fast_steps = min(4, horizon)
    q85_models, q50_models, reac_models = [], [], []
    for step in range(1, fast_steps + 1):
        reg85 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.86, max_iter=70, max_leaf_nodes=15,
            min_samples_leaf=40, random_state=42 + step,
        ).fit(X_tr, u[itr_valid + step])
        reg50 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.50, max_iter=65, max_leaf_nodes=15,
            min_samples_leaf=40, random_state=200 + step,
        ).fit(X_tr, u[itr_valid + step])
        reg_q = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=65, max_leaf_nodes=15,
            min_samples_leaf=40, random_state=400 + step,
        ).fit(X_tr, q[itr_valid + step])
        q85_models.append(reg85)
        q50_models.append(reg50)
        reac_models.append(reg_q)
    return q85_models, q50_models, reac_models


def count_sustained_events(series: np.ndarray, threshold: float) -> int:
    count = 0
    for i in range(1, len(series) - 2):
        if series[i - 1] < threshold <= float(series[i:i + 3].min()):
            count += 1
    return count


def simulate_receding_mpc(
    times,
    usage,
    telemetry,
    te_rows,
    te_scores,
    cutoff: float,
    t_to_i,
    direct_q85: np.ndarray,
    direct_q50: np.ndarray,
    direct_reac: np.ndarray,
    tcn_q_fan,
    tcn_q_reac,
    start_idx: int,
    stop_idx: int,
    peak_threshold: float,
    s_kva_p95_train: float,
    max_shed: float = DEFAULT_MAX_SHED,
):
    """Strictly causal Receding-Horizon Ratchet-Notch Tube-MPC + 120 kVAr TSC Capacitor Simulation."""
    u_actual = np.asarray(usage, dtype=float)
    qlag_actual = telemetry["lag_q"].copy()
    qlead_actual = telemetry["lead_q"].copy()
    co2_actual = telemetry["co2"].copy()

    u_ctrl = u_actual.copy()
    qlag_ctrl = qlag_actual.copy()
    pos_by_idx = {t_to_i[datetime.fromisoformat(r["issue_time"])]: p for p, r in enumerate(te_rows)}

    backlog = 0.0
    watch_until = -1
    ctrl_high_run = 0   # Strictly causal count of consecutive controlled slots >= peak_threshold observed through `i`!
    total_deferred = 0.0
    total_rebound = 0.0
    cap_switching_actions = 0
    total_kvarh_compensated = 0.0
    co2_shifted_kg = 0.0
    episode_starts = []

    co2_int_causal = np.zeros(len(u_actual), dtype=float)
    for idx in range(start_idx, stop_idx):
        u_w = u_actual[max(0, idx - 95):idx + 1]
        c_w = co2_actual[max(0, idx - 95):idx + 1]
        co2_int_causal[idx] = float(1000.0 * c_w.sum() / max(1.0, u_w.sum()))

    control_end = stop_idx - 16
    decay_prof = np.asarray([1.00, 0.97, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64,
                             0.58, 0.54, 0.50, 0.46, 0.43, 0.40, 0.38, 0.36], dtype=float)

    for i in range(start_idx, control_end):
        # Update strictly causal observed controlled high-load run length through `i`
        ctrl_high_run = (ctrl_high_run + 1) if float(u_ctrl[i]) >= peak_threshold else 0

        pos = pos_by_idx.get(i)
        cur_u = float(u_actual[i])
        if pos is not None:
            sc = float(te_scores[pos])
            if sc >= cutoff:
                watch_until = max(watch_until, i + 6)
            if tcn_q_fan is not None:
                k_dir = direct_q50.shape[1]
                q50_h = tcn_q_fan[pos, :, 1].astype(float).copy()
                q85_h = (0.5 * tcn_q_fan[pos, :, 2] + 0.5 * tcn_q_fan[pos, :, 3]).astype(float).copy()
                q92_h = tcn_q_fan[pos, :, 4].astype(float).copy()
                reac_h = tcn_q_reac[pos].astype(float).copy()
                q50_h[:k_dir] = 0.50 * direct_q50[pos] + 0.50 * q50_h[:k_dir]
                q85_h[:k_dir] = 0.50 * direct_q85[pos] + 0.50 * q85_h[:k_dir]
                q92_h[:k_dir] = 0.45 * direct_q85[pos] + 0.55 * q92_h[:k_dir]
                reac_h[:k_dir] = 0.50 * direct_reac[pos] + 0.50 * reac_h[:k_dir]
            else:
                q50_h = np.resize(direct_q50[pos], HORIZON)
                q85_h = np.resize(direct_q85[pos], HORIZON)
                q92_h = q85_h * 1.05
                reac_h = np.resize(direct_reac[pos], HORIZON)
            # Lowered arming floor (cur_u >= 40 kWh or steep startup ramp) so 08:15 strikes arm on time!
            if i <= watch_until and (cur_u >= 40.0 or float(q92_h[0]) >= 88.0):
                q92_h[:3] = np.maximum(q92_h[:3], np.maximum(cur_u + 22.0, peak_threshold + 14.0))
        else:
            # Already >= threshold at `i`: sustain MPC ratchet-notch protection across full multi-slot heat!
            if cur_u >= peak_threshold - 2.0 and (i <= watch_until + 4 or ctrl_high_run >= 1):
                watch_until = max(watch_until, i + 4)
            yest_h = u_actual[i - 95:i - 95 + HORIZON]
            q50_h = np.maximum(cur_u * decay_prof, 0.4 * cur_u + 0.6 * yest_h)
            q85_h = np.maximum(cur_u * np.minimum(1.03, decay_prof + 0.05), yest_h)
            q92_h = np.maximum(cur_u * np.minimum(1.07, decay_prof + 0.08), q85_h)
            reac_h = 0.65 * float(qlag_actual[i]) + 0.35 * qlag_actual[i - 95:i - 95 + HORIZON]

        # Arm MPC on active alert watch, on 2 consecutive observed high slots, OR during severe extreme-peak excursion!
        alert_active = (
            ((i <= watch_until) and (float(q92_h[:3].max()) >= peak_threshold - 7.0))
            or (ctrl_high_run >= 2 and i <= watch_until + 4)
            or (cur_u >= peak_threshold + 16.0)
        )
        upper_tube = q92_h if alert_active else q85_h

        # Strictly causal valley-only repayment interlock: NEVER repay deferred energy into weekday morning/lunch
        # furnace strike windows (07:00-09:00, 12:00-14:00) or warm ramps (q85 >= 54 or q92 >= 66 or cur_u >= 45)!
        t_next = times[i + 1]
        in_strike_window = (t_next.weekday() < 5) and (t_next.hour in (7, 8, 12, 13))
        low_alert_risk = (pos is None) or (float(te_scores[pos]) < 0.45 * cutoff)
        safe_deep_valley = (
            (not in_strike_window)
            and low_alert_risk
            and cur_u < 45.0
            and float(q85_h[0]) < 54.0
            and float(q92_h[0]) < 66.0
        )

        # Causal Switched Capacitor Bank Control for t+1
        c_steps = select_capacitor_steps(float(q50_h[0]), float(reac_h[0]), target_pf=0.94)
        if c_steps > 0:
            cap_kvarh = c_steps * CAP_STEP_KVARH
            removed_q = min(float(qlag_ctrl[i + 1]), cap_kvarh)
            qlag_ctrl[i + 1] -= removed_q
            total_kvarh_compensated += removed_q
            cap_switching_actions += 1

        if (not alert_active) and backlog <= 1e-6:
            continue

        if not alert_active:
            if safe_deep_valley and backlog > 1e-6:
                realized_r = min(min(DEFAULT_MAX_REBOUND, max_shed), backlog, max(0.0, 62.0 - float(q85_h[0])))
                if realized_r > 0.05:
                    u_ctrl[i + 1] += realized_r
                    backlog -= realized_r
                    total_rebound += realized_r
                    true_int = (1000.0 * co2_actual[i + 1] / u_actual[i + 1]) if u_actual[i + 1] > 2.0 else co2_int_causal[i]
                    co2_shifted_kg -= realized_r * true_int
            continue

        yest_u = u_actual[i - 95:i - 95 + HORIZON]
        yest_c = co2_actual[i - 95:i - 95 + HORIZON]
        co2_proj = np.where(yest_u > 8.0, 1000.0 * yest_c / np.maximum(1.0, yest_u), co2_int_causal[i])

        d_plan, r_plan = solve_receding_tube_milp(
            upper_tube_kwh=upper_tube,
            valley_ref_kwh=q50_h,
            co2_intensity_kg_kwh=co2_proj,
            peak_threshold=peak_threshold,
            backlog_kwh=backlog,
            alert_active=True,
            max_shed=max_shed,
            max_rebound=min(DEFAULT_MAX_REBOUND, max_shed),
            prev_high_run=ctrl_high_run,
        )

        # Receding-horizon step k=0 execution + causal 3rd-slot ratchet breaker + extreme-peak minimax guard
        d0 = float(d_plan[0])
        r0 = float(r_plan[0])
        if ctrl_high_run >= 2 and d0 < max_shed:
            d0 = max(d0, min(max_shed, max(0.0, float(upper_tube[0]) - (peak_threshold - 7.0))))
        if cur_u >= peak_threshold + 16.0:
            # Extreme global peak excursion guard (strictly causal: cur_u observed at t!)
            d0 = max(d0, min(max_shed, max(0.0, float(upper_tube[0]) - (peak_threshold + 12.0))))

        if d0 > 0.05:
            realized_d = min(d0, max(0.0, float(u_ctrl[i + 1]) - 5.0))
            if realized_d > 0.05:
                if (not episode_starts) or (i - episode_starts[-1][0] >= 8):
                    episode_starts.append((i, upper_tube.copy()))
                u_ctrl[i + 1] -= realized_d
                backlog += realized_d
                total_deferred += realized_d
                true_int = (1000.0 * co2_actual[i + 1] / u_actual[i + 1]) if u_actual[i + 1] > 2.0 else co2_int_causal[i]
                co2_shifted_kg += realized_d * true_int
        elif r0 > 0.05 and backlog > 0.0 and safe_deep_valley:
            realized_r = min(r0, backlog)
            u_ctrl[i + 1] += realized_r
            backlog -= realized_r
            total_rebound += realized_r
            true_int = (1000.0 * co2_actual[i + 1] / u_actual[i + 1]) if u_actual[i + 1] > 2.0 else co2_int_causal[i]
            co2_shifted_kg -= realized_r * true_int

    # Exact zero-error terminal flush in off-peak Dec 31 slots
    for i in range(control_end, stop_idx - 1):
        if backlog <= 1e-8:
            break
        pay = min(DEFAULT_MAX_REBOUND, backlog, max(0.0, peak_threshold - 25.0 - float(u_ctrl[i + 1])))
        if pay > 0:
            u_ctrl[i + 1] += pay
            backlog -= pay
            total_rebound += pay
    if backlog > 1e-8:
        u_ctrl[stop_idx - 1] += backlog
        total_rebound += backlog
        backlog = 0.0

    u_orig_s = u_actual[start_idx:stop_idx]
    u_ctrl_s = u_ctrl[start_idx:stop_idx]
    qlag_orig_s = qlag_actual[start_idx:stop_idx]
    qlag_ctrl_s = qlag_ctrl[start_idx:stop_idx]
    qlead_s = qlead_actual[start_idx:stop_idx]

    s_orig_kva = 4.0 * np.hypot(u_orig_s, qlag_orig_s - qlead_s)
    s_ctrl_kva = 4.0 * np.hypot(u_ctrl_s, qlag_ctrl_s - qlead_s)

    pf_orig = np.where(u_orig_s > 1.0, 100.0 * u_orig_s / np.maximum(0.01, np.hypot(u_orig_s, qlag_orig_s)), 100.0)
    pf_ctrl = np.where(u_ctrl_s > 1.0, 100.0 * u_ctrl_s / np.maximum(0.01, np.hypot(u_ctrl_s, qlag_ctrl_s)), 100.0)

    orig_peaks = count_sustained_events(u_orig_s, peak_threshold)
    shav_peaks = count_sustained_events(u_ctrl_s, peak_threshold)
    orig_high_slots = int(np.sum(u_orig_s >= peak_threshold))
    shav_high_slots = int(np.sum(u_ctrl_s >= peak_threshold))

    orig_pf_viol = int(np.sum((u_orig_s > 50.0) & (pf_orig < 90.0)))
    ctrl_pf_viol = int(np.sum((u_ctrl_s > 50.0) & (pf_ctrl < 90.0)))
    orig_kva_over = int(np.sum(s_orig_kva >= s_kva_p95_train))
    ctrl_kva_over = int(np.sum(s_ctrl_kva >= s_kva_p95_train))

    sample_episodes = []
    for ep_i, tube_forecast in episode_starts:
        if ep_i + 1 + HORIZON >= stop_idx:
            continue
        act_w = u_actual[ep_i + 1:ep_i + 1 + HORIZON]
        shv_w = u_ctrl[ep_i + 1:ep_i + 1 + HORIZON]
        s_act_w = 4.0 * np.hypot(act_w, qlag_actual[ep_i + 1:ep_i + 1 + HORIZON] - qlead_actual[ep_i + 1:ep_i + 1 + HORIZON])
        s_shv_w = 4.0 * np.hypot(shv_w, qlag_ctrl[ep_i + 1:ep_i + 1 + HORIZON] - qlead_actual[ep_i + 1:ep_i + 1 + HORIZON])
        def_ep = float(np.maximum(0.0, act_w - shv_w).sum())
        reb_ep = float(np.maximum(0.0, shv_w - act_w).sum())
        if def_ep < 2.0:
            continue
        sample_episodes.append({
            "issue_time": times[ep_i].isoformat(sep=" "),
            "onset_time": "",
            "deferred_kwh": round(def_ep, 2),
            "rebound_kwh": round(reb_ep, 2),
            "actual_max_kwh": round(float(act_w.max()), 2),
            "shaved_max_kwh": round(float(shv_w.max()), 2),
            "actual_max_kva": round(float(s_act_w.max()), 1),
            "compensated_max_kva": round(float(s_shv_w.max()), 1),
            "forecast_q80": [round(float(x), 2) for x in tube_forecast],
            "actual_window": [round(float(x), 2) for x in act_w],
            "shaved_window": [round(float(x), 2) for x in shv_w],
            "qlag_window": [round(float(x), 2) for x in qlag_actual[ep_i + 1:ep_i + 1 + HORIZON]],
            "delta_kwh": [round(float(x), 2) for x in (shv_w - act_w)],
        })
    sample_episodes.sort(key=lambda e: e["actual_max_kwh"] - e["shaved_max_kwh"], reverse=True)

    return {
        "max_shed_kwh_per_slot": max_shed,
        "dispatched_episodes": len(sample_episodes),
        "total_deferred_kwh": round(total_deferred, 3),
        "total_rebound_kwh": round(total_rebound, 3),
        "net_energy_error_kwh": round(float(u_ctrl_s.sum() - u_orig_s.sum()), 6),
        "original_sustained_peaks": orig_peaks,
        "shaved_sustained_peaks": shav_peaks,
        "peaks_prevented": orig_peaks - shav_peaks,
        "peak_prevention_rate": round((orig_peaks - shav_peaks) / max(1, orig_peaks), 4),
        "original_high_slots": orig_high_slots,
        "shaved_high_slots": shav_high_slots,
        "high_slots_eliminated": orig_high_slots - shav_high_slots,
        "original_max_demand_kw": round(float(4.0 * u_orig_s.max()), 2),
        "shaved_max_demand_kw": round(float(4.0 * u_ctrl_s.max()), 2),
        "demand_peak_shaved_kw": round(float(4.0 * (u_orig_s.max() - u_ctrl_s.max())), 2),
        "original_max_apparent_kva": round(float(s_orig_kva.max()), 2),
        "compensated_max_apparent_kva": round(float(s_ctrl_kva.max()), 2),
        "apparent_kva_peak_shaved": round(float(s_orig_kva.max() - s_ctrl_kva.max()), 2),
        "original_kva_overload_slots": orig_kva_over,
        "compensated_kva_overload_slots": ctrl_kva_over,
        "kva_overload_slots_eliminated": orig_kva_over - ctrl_kva_over,
        "original_pf_violation_slots": orig_pf_viol,
        "compensated_pf_violation_slots": ctrl_pf_viol,
        "pf_violations_eliminated": orig_pf_viol - ctrl_pf_viol,
        "pf_violation_reduction_pct": round(100.0 * (orig_pf_viol - ctrl_pf_viol) / max(1, orig_pf_viol), 2),
        "capacitor_switching_steps": cap_switching_actions,
        "total_reactive_compensated_kvarh": round(total_kvarh_compensated, 2),
        "net_co2_shifted_from_peaks_kg": round(max(0.0, co2_shifted_kg), 2),
        "sample_episodes": sample_episodes[:10],
    }


def solve_dispatch_milp(forecast_kwh, peak_threshold, max_shed=15.0, max_rebound=15.0, max_slots=4):
    f_arr = np.asarray(forecast_kwh, dtype=float)
    co2_arr = np.full(len(f_arr), 0.46, dtype=float)
    return solve_receding_tube_milp(
        upper_tube_kwh=f_arr,
        valley_ref_kwh=f_arr,
        co2_intensity_kg_kwh=co2_arr,
        peak_threshold=peak_threshold,
        backlog_kwh=0.0,
        alert_active=True,
        max_shed=max_shed,
        max_rebound=max_rebound,
    )


def main():
    times, usage, telemetry = load_full_telemetry()
    t_to_i = {t: idx for idx, t in enumerate(times)}
    base_mat = build_causal_base_matrix(times, usage, telemetry)

    train_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    threshold = float(np.quantile(usage[:train_end], 0.95, method="inverted_cdf"))
    s_kva_p95_train = float(np.quantile(telemetry["s_kva"][:train_end], 0.95))
    feat_mat = with_fold_priors(base_mat, times, usage, train_end, threshold)
    sust_floor = compute_sustained_floor(usage, max_idx=train_end)
    max1h = compute_next1h_max(usage, max_idx=train_end)

    tr_rows, _ = build_period(times, usage, threshold, 0, train_end)
    va_rows, va_ev = build_period(times, usage, threshold, train_end, val_end)
    te_rows, te_ev = build_period(times, usage, threshold, val_end, len(times))
    val_days = (VALIDATION_END - TRAIN_END).days

    itr = row_indices(tr_rows, t_to_i)
    iva = row_indices(va_rows, t_to_i)
    ite = row_indices(te_rows, t_to_i)
    models = fit_ensemble(
        feat_mat[itr], labels(tr_rows), lead_labels(tr_rows),
        sust_floor[itr], max1h[itr], threshold,
    )

    itr_h_valid = itr[itr + HORIZON < train_end]
    q85_m, q50_m, reac_m = fit_direct_forecasters(feat_mat[itr_h_valid], usage, telemetry["lag_q"], itr_h_valid, HORIZON)
    X_te = feat_mat[ite]
    direct_q85 = np.column_stack([m.predict(X_te) for m in q85_m])
    direct_q50 = np.column_stack([m.predict(X_te) for m in q50_m])
    direct_reac = np.column_stack([np.maximum(0.0, m.predict(X_te)) for m in reac_m])

    rm_val, _ = load_native_suite_holdout("validation", va_rows)
    rm_test, _ = load_native_suite_holdout("test", te_rows)
    tcn_npz = load_tcn_scores()
    tcn_va = extract_tcn_blend(tcn_npz, "holdout_val", threshold)
    tcn_te = extract_tcn_blend(tcn_npz, "holdout_test", threshold)
    tcn_q_fan = tcn_npz["holdout_test_q_fan"] if (tcn_npz is not None and "holdout_test_q_fan" in tcn_npz) else None
    tcn_q_reac = tcn_npz["holdout_test_q_reac"] if (tcn_npz is not None and "holdout_test_q_reac" in tcn_npz) else None

    va_scores, _ = score_ensemble(models, feat_mat[iva], threshold, rm_val, tcn_va)
    te_scores, _ = score_ensemble(models, feat_mat[ite], threshold, rm_test, tcn_te)
    attach_scores(va_rows, "consensus", va_scores)
    attach_scores(te_rows, "consensus", te_scores)

    tier_results = {}
    for key, label, apd in TIERS:
        cutoff, _ = select_tier_cutoff(va_rows, va_ev, "consensus", val_days, apd)
        sim = simulate_receding_mpc(
            times, usage, telemetry, te_rows, te_scores, cutoff, t_to_i,
            direct_q85, direct_q50, direct_reac, tcn_q_fan, tcn_q_reac,
            val_end, len(times), threshold, s_kva_p95_train, max_shed=DEFAULT_MAX_SHED,
        )
        tier_results[key] = {"label": label, "cutoff": float(cutoff), **sim}

    t3_cutoff = tier_results["tier3_early_watch"]["cutoff"]
    flexibility_curve = []
    for cap_kwh in (10.0, 15.0, 20.0, 24.0, 28.0):
        s_cap = simulate_receding_mpc(
            times, usage, telemetry, te_rows, te_scores, t3_cutoff, t_to_i,
            direct_q85, direct_q50, direct_reac, tcn_q_fan, tcn_q_reac,
            val_end, len(times), threshold, s_kva_p95_train, max_shed=cap_kwh,
        )
        flexibility_curve.append({
            "max_shed_kwh_slot": cap_kwh,
            "max_shed_kw": cap_kwh * 4.0,
            "pct_of_plant_peak": round(100.0 * (cap_kwh * 4.0) / s_cap["original_max_demand_kw"], 1),
            "peaks_prevented": s_cap["peaks_prevented"],
            "remaining_peaks": s_cap["shaved_sustained_peaks"],
            "high_slots_eliminated": s_cap["high_slots_eliminated"],
            "demand_peak_shaved_kw": s_cap["demand_peak_shaved_kw"],
            "apparent_kva_peak_shaved": s_cap["apparent_kva_peak_shaved"],
            "net_energy_error_kwh": s_cap["net_energy_error_kwh"],
        })

    report = {
        "controller": "Sliding-Window 3-Slot Ratchet-Notch Conformal Tube-MPC + 120 kVAr TSC Capacitor Co-Optimizer",
        "horizon_minutes": HORIZON * 15,
        "max_shed_kwh_per_slot": DEFAULT_MAX_SHED,
        "max_rebound_kwh_per_slot": DEFAULT_MAX_REBOUND,
        "capacitor_bank_kvar": MAX_CAP_STEPS * CAP_STEP_KVARH * 4.0,
        "peak_threshold_kwh": threshold,
        "train_apparent_kva_p95": round(s_kva_p95_train, 2),
        "holdout_dispatch_by_tier": tier_results,
        "flexibility_pareto_curve": flexibility_curve,
    }
    Path("results/dispatch_simulation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== SLIDING-WINDOW RATCHET-NOTCH CONFORMAL TUBE-MPC + PF CO-OPTIMIZER ===")
    print(json.dumps({
        k: {kk: vv for kk, vv in v.items() if kk != "sample_episodes"}
        for k, v in tier_results.items()
    }, indent=2))
    print("=== FLEXIBILITY SENSITIVITY CURVE (TIER 3) ===")
    print(json.dumps(flexibility_curve, indent=2))


if __name__ == "__main__":
    main()
