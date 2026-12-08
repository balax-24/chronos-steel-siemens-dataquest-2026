"""72-feature strictly causal electro-thermal, metallurgical, wavelet, spectral-FFT, and AC-phasor engine.

Every deterministic feature at index `i` uses ONLY observations at `<= i`.
Fold-dependent empirical shift priors (`slot_sustained_prior`, `slot_transient_prior`,
`slot_sustained_odds_ratio`) are fit strictly on `< train_stop - 6` and dynamically blend
between weekend and weekday shift tables whenever an active overtime weekend shift or
heavy Friday-to-Saturday campaign carryover is causally observed.
"""

import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from peak_warning import INPUT, INTERVAL

FEATURE_GROUPS = {
    "calendar_shift_cycle": [
        "time_sin", "time_cos", "time_sin_2", "time_cos_2",
        "time_sin_3", "time_cos_3", "week_sin", "is_weekend",
        "overtime_weekend_active",
    ],
    "active_load_state": [
        "latest_kwh", "lag_15m_kwh", "lag_30m_kwh", "lag_45m_kwh",
        "lag_1h_kwh", "mean_1h_kwh", "ema_thermal_2h_kwh", "ratio_to_4h_mean",
    ],
    "ramp_and_wavelet_kinematics": [
        "ramp_15m_kwh", "prev_ramp_15m_kwh", "accel_15m_kwh", "ramp_30m_kwh",
        "ramp_accel_30m_kwh", "ramp_1h_kwh", "ramp_2h_kwh", "haar_detail_1h",
        "haar_detail_2h", "spectral_tap_band_energy_4h",
    ],
    "metallurgical_batch_modes": [
        "tap_dip_reignition_score", "post_break_cold_start_score",
        "recent_peak_30_60m_max", "slots_since_high_90",
        "last_high_episode_len_4h", "sustained_3slot_runs_24h",
        "transient_1slot_spikes_24h", "campaign_persistence_ratio_24h",
        "same_day_sustained_peaks", "precursor_electrical_activity",
        "curtailment_regime_flag", "auxiliary_only_regime_flag",
    ],
    "short_horizon_regime_4h": [
        "mean_4h_kwh", "max_4h_kwh", "min_4h_kwh", "std_4h_kwh",
        "iqr_4h_kwh", "skew_proxy_4h", "active_fraction_2h", "high_fraction_4h",
    ],
    "diurnal_weekly_memory": [
        "mean_24h_kwh", "max_24h_kwh", "std_24h_kwh", "max_48h_kwh",
        "prev_workday_peak_carryover", "same_slot_yesterday_kwh",
        "yesterday_next1h_sust_floor_kwh", "same_slot_lastweek_kwh",
        "lastweek_next1h_sust_floor_kwh",
    ],
    "ac_phasor_reactive_telemetry": [
        "lagging_reactive_kvarh", "lagging_reactive_ramp_15m", "lagging_reactive_mean_1h",
        "leading_reactive_kvarh", "lagging_power_factor", "lagging_pf_ramp_15m",
        "pf_penalty_deficit", "apparent_power_kva", "apparent_power_ramp_kva",
        "tan_phi_inductive",
    ],
    "carbon_and_empirical_hazard": [
        "co2_tco2_latest", "co2_intensity_kg_per_kwh", "co2_rolling_1h_tco2",
        "slot_sustained_prior", "slot_transient_prior", "slot_sustained_odds_ratio",
    ],
}

PHYSICS_FEATURES = [name for group in FEATURE_GROUPS.values() for name in group]
assert len(PHYSICS_FEATURES) == 72, f"Expected 72 features, got {len(PHYSICS_FEATURES)}"

PRIOR_COLS = [
    PHYSICS_FEATURES.index("slot_sustained_prior"),
    PHYSICS_FEATURES.index("slot_transient_prior"),
    PHYSICS_FEATURES.index("slot_sustained_odds_ratio"),
]

_IDX_LATEST = PHYSICS_FEATURES.index("latest_kwh")
_IDX_MAX4 = PHYSICS_FEATURES.index("max_4h_kwh")
_IDX_RAMP15 = PHYSICS_FEATURES.index("ramp_15m_kwh")
_IDX_CARRY = PHYSICS_FEATURES.index("prev_workday_peak_carryover")

_EMA_WEIGHTS = np.asarray([0.78 ** j for j in range(8)], dtype=float)[::-1]
_EMA_WEIGHTS /= _EMA_WEIGHTS.sum()


def load_full_telemetry(path: Path = INPUT):
    """Load sorted continuous 15-minute readings and causal electrical/carbon telemetry."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = sorted(
            csv.DictReader(source),
            key=lambda r: datetime.strptime(r["date"], "%d/%m/%Y %H:%M"),
        )
    times = tuple(datetime.strptime(r["date"], "%d/%m/%Y %H:%M") for r in rows)
    usage = tuple(float(r["Usage_kWh"]) for r in rows)
    if any(b - a != INTERVAL for a, b in zip(times, times[1:])):
        raise ValueError("Expected a unique, continuous 15-minute timeline.")
    lag_q = np.asarray([float(r["Lagging_Current_Reactive.Power_kVarh"]) for r in rows], dtype=float)
    lead_q = np.asarray([float(r["Leading_Current_Reactive_Power_kVarh"]) for r in rows], dtype=float)
    lag_pf = np.asarray([float(r["Lagging_Current_Power_Factor"]) for r in rows], dtype=float)
    lead_pf = np.asarray([float(r["Leading_Current_Power_Factor"]) for r in rows], dtype=float)
    co2 = np.asarray([float(r["CO2(tCO2)"]) for r in rows], dtype=float)
    u_arr = np.asarray(usage, dtype=float)
    q_net = lag_q - lead_q
    s_kva = 4.0 * np.hypot(u_arr, q_net)
    telemetry = {
        "lag_q": lag_q,
        "lead_q": lead_q,
        "q_net": q_net,
        "lag_pf": lag_pf,
        "lead_pf": lead_pf,
        "co2": co2,
        "s_kva": s_kva,
    }
    return times, usage, telemetry


def _last_high_episode_len(window_16: np.ndarray, cutoff: float = 85.0) -> float:
    run = 0
    for val in window_16[::-1]:
        if val >= cutoff:
            run += 1
        elif run > 0:
            break
    return float(run)


def build_causal_base_matrix(times, usage, telemetry) -> np.ndarray:
    """Build deterministic 72-column causal matrix (cols 0..68 strictly <= i; 69..71 fold priors)."""
    u = np.asarray(usage, dtype=float)
    n = len(times)
    mat = np.zeros((n, len(PHYSICS_FEATURES)), dtype=float)

    lag_q = telemetry["lag_q"]
    lead_q = telemetry["lead_q"]
    lag_pf = telemetry["lag_pf"]
    co2 = telemetry["co2"]
    s_kva = telemetry["s_kva"]

    ge90 = u >= 90.0
    sust3_end_at = np.zeros(n, dtype=float)
    iso1_end_at = np.zeros(n, dtype=float)
    for k in range(2, n):
        if ge90[k - 2] and ge90[k - 1] and ge90[k]:
            sust3_end_at[k] = 1.0
        if (not ge90[k - 2]) and ge90[k - 1] and (not ge90[k]):
            iso1_end_at[k] = 1.0

    sust3_csum = np.cumsum(sust3_end_at)
    iso1_csum = np.cumsum(iso1_end_at)

    last_high_idx = -999
    for i in range(96, n):
        if ge90[i]:
            last_high_idx = i
        slots_since_high = float(min(96, i - last_high_idx))

        t = times[i]
        slot = t.hour * 4 + t.minute // 15
        phase = 2.0 * math.pi * slot / 96.0
        wphase = 2.0 * math.pi * (t.weekday() * 96 + slot) / (7.0 * 96.0)
        is_wknd = 1.0 if t.weekday() >= 5 else 0.0

        r2h = u[i - 7:i + 1]
        r4h = u[i - 15:i + 1]
        r24h = u[max(0, i - 95):i + 1]
        r48h = u[max(0, i - 191):i + 1]

        r4_mean = float(r4h.mean())
        r4_max = float(r4h.max())
        r24_max = float(r24h.max())
        q25, q50, q75 = np.quantile(r4h, (0.25, 0.50, 0.75))
        ema_2h = float(np.dot(r2h, _EMA_WEIGHTS))

        mean_1h = float(u[i - 3:i + 1].mean())
        prev_1h = float(u[i - 7:i - 3].mean())
        haar_1h = 0.5 * (u[i] + u[i - 1]) - 0.5 * (u[i - 2] + u[i - 3])
        haar_2h = mean_1h - prev_1h

        # Causal 4-hour rFFT energy in EAF tap-to-tap harmonic band (periods 48-120 min -> bins 2, 3, 4)
        fft_mag = np.abs(np.fft.rfft(r4h - r4_mean))
        tap_band_energy = float(math.log1p(float(np.sum(fft_mag[2:5] ** 2)) / 16.0))

        ramp_15 = float(u[i] - u[i - 1])
        ramp_30 = float(u[i] - u[i - 2])
        ramp_accel_30 = ramp_30 - float(u[i - 2] - u[i - 4])
        q_ramp_15 = float(lag_q[i] - lag_q[i - 1])
        lead_drop_15 = float(lead_q[i - 1] - lead_q[i])

        # Strictly causal same-day cumulative sustained peaks & same-day peak ceiling (strictly <= i)
        day_start = max(0, i - slot)
        same_day_sust = float(sust3_csum[i] - (sust3_csum[day_start - 1] if day_start > 0 else 0.0))
        same_day_max = float(u[day_start:i + 1].max())
        s_kva_4h_max = float(s_kva[i - 15:i + 1].max())
        prev_workday_carry = float(u[max(0, i - 96):max(1, i - 48)].max()) if i >= 96 else r24_max

        # Strictly causal overtime-weekend, precursor, deep-curtailment & auxiliary-only regime detectors!
        overtime_wknd = 1.0 if (
            is_wknd > 0.5
            and (
                u[i] >= 28.0
                or r4_max >= 52.0
                or (u[i] >= 16.0 and ramp_15 >= 8.0 and prev_workday_carry >= 95.0)
            )
        ) else 0.0
        precursor_active = 1.0 if (
            u[i] >= 12.0 or ramp_15 >= 3.0 or q_ramp_15 >= 2.0 or lead_drop_15 >= 2.0 or float(r2h.max()) >= 25.0
        ) else 0.0
        curtailment_flag = 1.0 if r24_max < 45.0 else 0.0
        aux_only_flag = 1.0 if (
            (r4_max < 74.0 and r24_max < 78.0 and s_kva_4h_max < 325.0)
            or (t.hour >= 10 and same_day_max < 75.0 and u[i] < 74.0 and lag_q[i] < 24.0)
        ) else 0.0

        recent_3_max = float(max(u[i - 3], u[i - 2], u[i - 1]))
        tap_dip = max(0.0, recent_3_max - u[i]) if (u[i] >= 55.0 and recent_3_max >= 90.0) else 0.0
        prev6_min = float(u[i - 6:i].min())
        cold_start = max(0.0, u[i] - prev6_min) if prev6_min < 15.0 else 0.0
        recent_30_60_max = float(max(u[i - 4], u[i - 3], u[i - 2]))
        ep_len_4h = _last_high_episode_len(r4h, 85.0)

        lo24 = max(0, i - 95)
        sust_24h = float(sust3_csum[i] - (sust3_csum[lo24 - 1] if lo24 > 0 else 0.0))
        trans_24h = float(iso1_csum[i] - (iso1_csum[lo24 - 1] if lo24 > 0 else 0.0))
        camp_ratio = (sust_24h + 0.5) / (trans_24h + 1.0)

        yest_sust_floor = max(float(u[i - 96 + k:i - 96 + k + 3].min()) for k in range(1, 5))
        if i >= 672:
            wk_same = float(u[i - 672])
            wk_sust_floor = max(float(u[i - 672 + k:i - 672 + k + 3].min()) for k in range(1, 5))
        else:
            wk_same = float(u[i - 96])
            wk_sust_floor = yest_sust_floor

        pf_def = max(0.0, 90.0 - lag_pf[i]) if u[i] > 20.0 else 0.0

        mat[i] = [
            # 1. calendar_shift_cycle (9)
            math.sin(phase), math.cos(phase),
            math.sin(2.0 * phase), math.cos(2.0 * phase),
            math.sin(3.0 * phase), math.cos(3.0 * phase),
            math.sin(wphase), is_wknd, overtime_wknd,
            # 2. active_load_state (8)
            u[i], u[i - 1], u[i - 2], u[i - 3],
            u[i - 4], mean_1h, ema_2h, u[i] / (r4_mean + 1.0),
            # 3. ramp_and_wavelet_kinematics (10)
            ramp_15, u[i - 1] - u[i - 2], ramp_15 - (u[i - 1] - u[i - 2]),
            ramp_30, ramp_accel_30, u[i] - u[i - 4], u[i] - u[i - 8],
            haar_1h, haar_2h, tap_band_energy,
            # 4. metallurgical_batch_modes (12)
            tap_dip, cold_start, recent_30_60_max, slots_since_high,
            ep_len_4h, sust_24h, trans_24h, camp_ratio,
            same_day_sust, precursor_active, curtailment_flag, aux_only_flag,
            # 5. short_horizon_regime_4h (8)
            r4_mean, r4_max, float(r4h.min()), float(r4h.std()),
            float(q75 - q25), float(r4_mean - q50),
            float((r2h > 20.0).mean()), float((r4h > 80.0).mean()),
            # 6. diurnal_weekly_memory (9)
            float(r24h.mean()), r24_max, float(r24h.std()), float(r48h.max()),
            prev_workday_carry, u[i - 96], yest_sust_floor, wk_same, wk_sust_floor,
            # 7. ac_phasor_reactive_telemetry (10)
            lag_q[i], q_ramp_15, float(lag_q[i - 3:i + 1].mean()),
            lead_q[i], lag_pf[i], lag_pf[i] - lag_pf[i - 1],
            pf_def, s_kva[i], s_kva[i] - s_kva[i - 1], lag_q[i] / (u[i] + 1.0),
            # 8. carbon_and_empirical_hazard (6; last 3 filled per fold)
            co2[i], 1000.0 * co2[i] / (u[i] + 0.5), float(co2[i - 3:i + 1].sum()),
            0.0, 0.0, 1.0,
        ]
    return mat


def fit_prior_tables(times, usage, train_stop: int, threshold: float):
    """Fit fold-isolated empirical shift-hazard tables strictly on `< train_stop - 6`."""
    u = np.asarray(usage, dtype=float)
    limit = max(97, train_stop - 6)
    sust_starts = {
        j for j in range(1, limit + 3)
        if j + 3 <= train_stop and u[j - 1] < threshold <= float(u[j:j + 3].min())
    }

    tot_cnt = np.zeros((2, 96), dtype=float)
    sust_cnt = np.zeros((2, 96), dtype=float)
    trans_cnt = np.zeros((2, 96), dtype=float)

    for i in range(96, limit):
        if u[i] >= threshold:
            continue
        t = times[i]
        wk = 1 if t.weekday() >= 5 else 0
        sl = t.hour * 4 + t.minute // 15
        has_sust = any((i + k) in sust_starts for k in range(1, 5))
        has_trans = (not has_sust) and (float(u[i + 1:i + 5].max()) >= threshold)
        for dsl in (-1, 0, 1):
            w = 1.0 if dsl == 0 else 0.5
            s_idx = (sl + dsl) % 96
            tot_cnt[wk, s_idx] += w
            if has_sust:
                sust_cnt[wk, s_idx] += w
            elif has_trans:
                trans_cnt[wk, s_idx] += w

    g_sust = float(sust_cnt.sum() / max(1.0, tot_cnt.sum()))
    g_trans = float(trans_cnt.sum() / max(1.0, tot_cnt.sum()))
    prior_strength = 18.0
    p_sust_tbl = (sust_cnt + prior_strength * g_sust) / (tot_cnt + prior_strength)
    p_trans_tbl = (trans_cnt + prior_strength * g_trans) / (tot_cnt + prior_strength)
    odds_tbl = (p_sust_tbl + 0.002) / (p_trans_tbl + 0.008)
    return {"p_sust": p_sust_tbl, "p_trans": p_trans_tbl, "odds": odds_tbl}


def apply_prior_tables(base_mat: np.ndarray, times, prior_tables: dict) -> np.ndarray:
    """Attach pre-fitted shift-hazard priors with strictly causal overtime-weekend regime blending."""
    out = base_mat.copy()
    c_sust, c_trans, c_odds = PRIOR_COLS
    p_sust_tbl = prior_tables["p_sust"]
    p_trans_tbl = prior_tables["p_trans"]
    odds_tbl = prior_tables["odds"]
    for i, t in enumerate(times):
        sl = t.hour * 4 + t.minute // 15
        if t.weekday() < 5:
            out[i, c_sust] = p_sust_tbl[0, sl]
            out[i, c_trans] = p_trans_tbl[0, sl]
            out[i, c_odds] = odds_tbl[0, sl]
        else:
            # Smooth causal blend toward active weekday prior when an overtime Saturday/Sunday shift is running
            # or a Friday-to-Saturday heavy campaign carryover begins ramping!
            activity = max(float(out[i, _IDX_LATEST]), float(out[i, _IDX_MAX4]))
            w_ot = float(np.clip((activity - 22.0) / 30.0, 0.0, 1.0))
            if float(out[i, _IDX_RAMP15]) >= 12.0 and float(out[i, _IDX_LATEST]) >= 22.0:
                w_ot = max(w_ot, 0.85)
            elif float(out[i, _IDX_CARRY]) >= 95.0 and float(out[i, _IDX_RAMP15]) >= 6.0 and float(out[i, _IDX_LATEST]) >= 14.0:
                w_ot = max(w_ot, 0.72)
            out[i, c_sust] = w_ot * p_sust_tbl[0, sl] + (1.0 - w_ot) * p_sust_tbl[1, sl]
            out[i, c_trans] = w_ot * p_trans_tbl[0, sl] + (1.0 - w_ot) * p_trans_tbl[1, sl]
            out[i, c_odds] = w_ot * odds_tbl[0, sl] + (1.0 - w_ot) * odds_tbl[1, sl]
    return out


def with_fold_priors(base_mat: np.ndarray, times, usage, train_stop: int, threshold: float) -> np.ndarray:
    """Return a copy of `base_mat` with empirical shift hazard priors fit ONLY on `< train_stop`."""
    tables = fit_prior_tables(times, usage, train_stop, threshold)
    return apply_prior_tables(base_mat, times, tables)
