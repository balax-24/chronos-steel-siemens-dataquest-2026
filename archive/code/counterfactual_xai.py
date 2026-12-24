"""Exact Coalitional 8-Domain Shapley Attribution (2^8 = 256 Exact Subsets — Zero Sampling Error!)
+ Minimal-Action Operator Counterfactual Recourse Engine for CHRONOS-STEEL v4."""

import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from advanced_pipeline import (
    ADVANCED_FEATURES,
    extract_tcn_blend,
    load_native_suite_holdout,
    load_tcn_scores,
    row_indices,
    score_ensemble,
    select_tier_cutoff,
)
from peak_warning import TRAIN_END, VALIDATION_END, build_period
from physics_engine import FEATURE_GROUPS, build_causal_base_matrix, load_full_telemetry, with_fold_priors
from train_peak_warning import attach_scores


def exact_group_shapley(models, x_ref_med: np.ndarray, x_obs: np.ndarray, threshold: float, nat_s: float, tcn_s: float):
    """Compute MATHEMATICALLY EXACT Shapley values over all 2^8 = 256 subsets of the 8 physics domains.

    Satisfies the Shapley Efficiency Axiom: sum(phi_i) == f(x_obs) - f(x_ref_med) exactly!
    """
    groups = list(FEATURE_GROUPS.items())
    m = len(groups)  # 8 -> 2^8 = 256 subsets
    idx_groups = [[ADVANCED_FEATURES.index(col) for col in cols] for _, cols in groups]

    # Build all 256 coalition vectors in a single vectorized batch call!
    X_batch = np.repeat(x_ref_med.reshape(1, -1), 1 << m, axis=0)
    for mask in range(1 << m):
        for g in range(m):
            if mask & (1 << g):
                X_batch[mask, idx_groups[g]] = x_obs[idx_groups[g]]

    vals, _ = score_ensemble(
        models,
        X_batch,
        threshold,
        np.full(1 << m, nat_s, dtype=float),
        np.full(1 << m, tcn_s, dtype=float),
    )

    fact = [math.factorial(k) for k in range(m + 1)]
    phi = np.zeros(m, dtype=float)
    for g in range(m):
        bit = 1 << g
        for mask in range(1 << m):
            if mask & bit:
                continue
            s_sz = bin(mask).count("1")
            w = fact[s_sz] * fact[m - s_sz - 1] / fact[m]
            phi[g] += w * (vals[mask | bit] - vals[mask])

    total_diff = float(vals[(1 << m) - 1] - vals[0])
    efficiency_err = abs(float(phi.sum()) - total_diff)
    out = [
        {"group": groups[g][0], "shapley_value": round(float(phi[g]), 6)}
        for g in range(m)
    ]
    out.sort(key=lambda d: -abs(d["shapley_value"]))
    return {
        "base_value": round(float(vals[0]), 6),
        "predicted_value": round(float(vals[(1 << m) - 1]), 6),
        "efficiency_error": round(efficiency_err, 10),
        "exact_coalitions_evaluated": 1 << m,
        "contributions": out,
    }


def minimal_counterfactual_recourse(models, x_obs: np.ndarray, threshold: float, target_cutoff: float, nat_s: float, tcn_s: float):
    """Find minimum actionable physical trim (active kWh + reactive kVArh + PF) to de-escalate alert."""
    i_u = ADVANCED_FEATURES.index("latest_kwh")
    i_r = ADVANCED_FEATURES.index("ramp_15m_kwh")
    i_q = ADVANCED_FEATURES.index("lagging_reactive_kvarh")
    i_kva = ADVANCED_FEATURES.index("apparent_power_kva")
    i_pf = ADVANCED_FEATURES.index("lagging_power_factor")
    i_pfd = ADVANCED_FEATURES.index("pf_penalty_deficit")

    base_sc = float(score_ensemble(models, x_obs.reshape(1, -1), threshold, [nat_s], [tcn_s])[0][0])
    if base_sc < target_cutoff:
        return {"alert_triggered": False, "action_needed": "Monitor only — already below threshold", "trim_kwh": 0.0, "tsc_kvar_steps": 0, "new_score": round(base_sc, 5)}

    best = None
    for trim_kwh in range(2, 34, 2):
        for cap_steps in (0, 1, 2, 3, 4):
            xc = x_obs.copy()
            xc[i_u] = max(5.0, x_obs[i_u] - trim_kwh)
            xc[i_r] = x_obs[i_r] - trim_kwh
            new_q = max(0.0, x_obs[i_q] - cap_steps * 5.0)
            xc[i_q] = new_q
            xc[i_kva] = 4.0 * math.hypot(xc[i_u], new_q)
            new_pf = 100.0 * xc[i_u] / max(0.01, math.hypot(xc[i_u], new_q)) if xc[i_u] > 1.0 else 100.0
            xc[i_pf] = min(100.0, new_pf)
            xc[i_pfd] = max(0.0, 90.0 - xc[i_pf]) if xc[i_u] > 20.0 else 0.0
            sc = float(score_ensemble(models, xc.reshape(1, -1), threshold, [nat_s], [tcn_s])[0][0])
            if sc < target_cutoff:
                effort = trim_kwh + 1.5 * cap_steps
                if best is None or effort < best["effort"]:
                    best = {
                        "effort": effort,
                        "alert_triggered": True,
                        "orig_score": round(base_sc, 5),
                        "new_score": round(sc, 5),
                        "trim_kwh": float(trim_kwh),
                        "trim_kw": float(trim_kwh * 4.0),
                        "tsc_kvar_steps": int(cap_steps),
                        "tsc_kvar": int(cap_steps * 20),
                        "action_needed": f"Trim {trim_kwh * 4} kW ({trim_kwh} kWh/slot) aux load + engage {cap_steps} TSC steps ({cap_steps * 20} kVAr)",
                    }
    if best is None:
        return {
            "alert_triggered": True,
            "orig_score": round(base_sc, 5),
            "new_score": round(base_sc, 5),
            "trim_kwh": 32.0,
            "trim_kw": 128.0,
            "tsc_kvar_steps": 4,
            "tsc_kvar": 80,
            "action_needed": "Escalate to BESS + Shift Lead: trim >=128 kW or stagger next EAF tap cycle",
        }
    best.pop("effort", None)
    return best


def main() -> None:
    times, usage, telemetry = load_full_telemetry()
    t_to_i = {t: i for i, t in enumerate(times)}
    base_mat = build_causal_base_matrix(times, usage, telemetry)
    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    threshold = float(np.quantile(usage[:tr_end], 0.95, method="inverted_cdf"))
    fm = with_fold_priors(base_mat, times, usage, tr_end, threshold)

    tr_r, _ = build_period(times, usage, threshold, 0, tr_end)
    va_r, va_ev = build_period(times, usage, threshold, tr_end, val_end)
    te_r, te_ev = build_period(times, usage, threshold, val_end, len(times))
    itr, iva, ite = row_indices(tr_r, t_to_i), row_indices(va_r, t_to_i), row_indices(te_r, t_to_i)

    models = joblib.load("results/advanced_model.joblib")["models"]
    rm_va, _ = load_native_suite_holdout("validation", va_r)
    rm_te, _ = load_native_suite_holdout("test", te_r)
    tcn_npz = load_tcn_scores()
    tcn_va = extract_tcn_blend(tcn_npz, "holdout_val", threshold)
    tcn_te = extract_tcn_blend(tcn_npz, "holdout_test", threshold)
    va_sc, _ = score_ensemble(models, fm[iva], threshold, rm_va, tcn_va)
    attach_scores(va_r, "c", va_sc)
    val_days = (VALIDATION_END - TRAIN_END).days
    t1_cut, _ = select_tier_cutoff(va_r, va_ev, "c", val_days, 0.50)

    x_med = np.median(fm[itr], axis=0)
    adv = json.loads(Path("results/advanced_evaluation.json").read_text(encoding="utf-8"))
    te_pos = {r["issue_time"]: idx for idx, r in enumerate(te_r)}

    shapley_cases = []
    for rc in adv["locked_holdout_nov_dec"]["replay_cases"]:
        issue_t = rc["issue"]
        pos = te_pos.get(issue_t)
        x_vec = fm[t_to_i[datetime.fromisoformat(issue_t)]]
        nat_s = float(rm_te[pos]) if pos is not None else 0.02
        tcn_s = float(tcn_te[pos]) if (pos is not None and tcn_te is not None) else 0.02
        shap = exact_group_shapley(models, x_med, x_vec, threshold, nat_s, tcn_s)
        cf = minimal_counterfactual_recourse(models, x_vec, threshold, t1_cut, nat_s, tcn_s)
        shapley_cases.append({
            "title": rc["title"],
            "issue": issue_t,
            "onset": rc["onset"],
            "exact_shapley": shap,
            "counterfactual_recourse": cf,
        })

    # Compute Failure-Mode Taxonomy across all 20 holdout events for Tier 3
    t3_alerts = adv["locked_holdout_nov_dec"]["tiers"]["tier3_early_watch"]["selected_alerts"]
    caught = {a["onset_time"] for a in t3_alerts if a["onset_time"]}
    missed = [e for e in sorted(te_ev) if e not in caught]
    missed_diag = []
    for ev in missed:
        ev_idx = t_to_i[datetime.fromisoformat(ev)]
        u_pre = [round(float(usage[ev_idx - k]), 1) for k in (4, 3, 2, 1)]
        prev_day_same = float(usage[ev_idx - 96])
        if max(u_pre[:3]) < 15.0 and u_pre[-1] >= 45.0:
            mode = "Ultra-Abrupt Cold-Furnace Arc Strike"
        elif datetime.fromisoformat(ev).weekday() >= 5:
            mode = "Weekend Overtime First Cold Start"
        elif max(usage[max(0, ev_idx - 24):ev_idx]) >= threshold:
            mode = "Same-Shift Multi-Heat Rapid Re-Ignition"
        else:
            mode = "Atypical Mid-Shift Ramp (Low Historical Prior)"
        missed_diag.append({"onset": ev, "pre_kwh_60_to_15m": u_pre, "yesterday_same_slot_kwh": round(prev_day_same, 1), "diagnosis": mode})

    out = {
        "method": "Exact Coalitional 8-Domain Shapley (2^8 = 256 subsets, zero Monte-Carlo error) + Minimal-Action Counterfactual Recourse",
        "tier1_deescalation_cutoff": round(float(t1_cut), 5),
        "cases": shapley_cases,
        "missed_peak_taxonomy": missed_diag,
    }
    Path("results/counterfactual_xai.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    max_err = max(c["exact_shapley"]["efficiency_error"] for c in shapley_cases)
    print(f"Computed exact 256-coalition Shapley for {len(shapley_cases)} holdout scenarios (max efficiency err: {max_err:.2e})")
    for c in shapley_cases[:3]:
        top = c["exact_shapley"]["contributions"][0]
        print(f"  {c['title']}: top={top['group']} ({top['shapley_value']:+.4f}) | recourse={c['counterfactual_recourse']['action_needed']}")


if __name__ == "__main__":
    main()
