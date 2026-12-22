"""CHRONOS-STEEL v4: Quad-Paradigm Meta-Architecture!
Combines ALL 4 genuinely distinct AI paradigms under strict zero-leakage chronological evaluation:
  Paradigm 1: Physics-Informed Tabular & Bayes-Contrastive Zoo
              (HGBT + XGBoost 3.5 + LightGBM 4.7 + ExtraTrees + RandomForest + LogisticRegression)
  Paradigm 2: Native Executed Siemens RapidMiner AI Studio 2609.0.2 Suite
              (Stages 00..04 + 24-branch Walk-Forward RMPs)
  Paradigm 3: ChronosSteelNet v2 (CUDA Dilated Causal TCN + rFFT Spectral + 4-Head Attention)
  Paradigm 4: PatchFurnaceTransformer v4 (CUDA Multi-Res PatchTST + RoPE + AC-Phasor FiLM + Focal/Rank Loss)

Also executes a 5-Step Architecture Ablation Ladder, 40-Peak Exact McNemar, 245-Day Bootstrap PR-AUC,
and Calibrated Murphy Elementary-Score Dominance.
"""

import json
import math
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from advanced_pipeline import (
    ADVANCED_FEATURES,
    TIERS,
    apply_platt_calibrator,
    compute_next1h_max,
    compute_sustained_floor,
    extract_tcn_blend,
    fit_ensemble,
    fit_platt_calibrator,
    load_native_suite_holdout,
    load_native_wf64,
    load_tcn_scores,
    read_rm_csv_binary,
    row_indices,
    score_ensemble,
    select_tier_cutoff,
    select_walk_forward_cutoff,
)
from peak_warning import TRAIN_END, VALIDATION_END, build_period
from physics_engine import build_causal_base_matrix, load_full_telemetry, with_fold_priors
from train_peak_warning import attach_scores, evaluate, labels
from verification_suite import mcnemar_exact, murphy_elementary_scores, paired_ap_bootstrap
from walk_forward import MONTHS, fold_periods, lead_labels


def fit_gbdt_zoo(X_tr: np.ndarray, y_tr: np.ndarray):
    """Fit diverse XGBoost + LightGBM + ExtraTrees models strictly on chronological training fold."""
    y_int = np.asarray(y_tr, dtype=int)
    pos = max(1, int(y_int.sum()))
    neg = max(1, int(len(y_int) - pos))
    spw = min(14.0, math.sqrt(neg / pos))

    xgb_clf = xgb.XGBClassifier(
        n_estimators=220, max_depth=4, learning_rate=0.04,
        subsample=0.80, colsample_bytree=0.70, reg_lambda=4.0,
        min_child_weight=12, scale_pos_weight=spw,
        eval_metric="logloss", random_state=42, n_jobs=6, verbosity=0,
    ).fit(X_tr, y_int)

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=220, num_leaves=15, learning_rate=0.04,
        subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
        min_child_samples=45, reg_lambda=4.0, scale_pos_weight=spw,
        random_state=42, n_jobs=6, verbose=-1,
    ).fit(X_tr, y_int)

    et_clf = ExtraTreesClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=14,
        max_features="sqrt", n_jobs=-1, random_state=42,
    ).fit(X_tr, y_int)

    return {"xgb": xgb_clf, "lgb": lgb_clf, "et": et_clf}


def score_gbdt_zoo(zoo, X: np.ndarray):
    p_x = np.clip(zoo["xgb"].predict_proba(X)[:, 1], 1e-4, 0.999)
    p_l = np.clip(zoo["lgb"].predict_proba(X)[:, 1], 1e-4, 0.999)
    p_e = np.clip(zoo["et"].predict_proba(X)[:, 1], 1e-4, 0.999)
    # Rescale spw-inflated log-odds gently via power calibration proxy
    p_xc = p_x / (p_x + 3.0 * (1.0 - p_x) + 1e-8)
    p_lc = p_l / (p_l + 3.0 * (1.0 - p_l) + 1e-8)
    return 0.36 * p_xc + 0.34 * p_lc + 0.30 * p_e, {"xgb": p_x, "lgb": p_l, "et": p_e}


def load_patch_preds():
    p = Path("results/patch_transformer_predictions.npz")
    return np.load(p) if p.exists() else None


def extract_patch_blend(npz, prefix: str, threshold: float):
    if npz is None or f"{prefix}_surv_score" not in npz:
        return None
    surv = np.asarray(npz[f"{prefix}_surv_score"], dtype=float)
    sust = np.asarray(npz[f"{prefix}_sust_prob"], dtype=float)
    e30 = np.asarray(npz[f"{prefix}_early30_prob"], dtype=float)
    qfl = np.asarray(npz[f"{prefix}_q80_sust_floor"], dtype=float)
    sust_c = sust / (sust + 3.5 * (1.0 - sust) + 1e-8)
    p_qf = 1.0 / (1.0 + np.exp(-(qfl - threshold + 5.0) / 8.5))
    return 0.42 * surv + 0.18 * e30 + 0.22 * sust_c + 0.18 * p_qf


def load_rm_v4_enhanced(split: str, rows):
    n = len(rows)
    base_rm, parts = load_native_suite_holdout(split, rows)
    suite = Path("rapidminer/native_suite")
    rf4 = read_rm_csv_binary(suite / f"rm_v4_rf_{split}_scores.csv", n)
    gb4 = read_rm_csv_binary(suite / f"rm_v4_gbt_{split}_scores.csv", n)
    if rf4 is not None and gb4 is not None:
        parts["rm_v4_rf"] = rf4
        parts["rm_v4_gbt"] = gb4
        return 0.45 * base_rm + 0.40 * rf4 + 0.15 * gb4, parts
    return base_rm, parts


def apply_physical_gate(score: np.ndarray, X: np.ndarray):
    i_m24 = ADVANCED_FEATURES.index("max_24h_kwh")
    i_lat = ADVANCED_FEATURES.index("latest_kwh")
    i_m4 = ADVANCED_FEATURES.index("max_4h_kwh")
    i_cold = ADVANCED_FEATURES.index("post_break_cold_start_score")
    i_prec = ADVANCED_FEATURES.index("precursor_electrical_activity")
    i_curt = ADVANCED_FEATURES.index("curtailment_regime_flag")
    i_aux = ADVANCED_FEATURES.index("auxiliary_only_regime_flag")
    i_ot = ADVANCED_FEATURES.index("overtime_weekend_active")

    shut = ((X[:, i_curt] > 0.5) & (X[:, i_lat] < 40.0)) | ((X[:, i_m24] < 25.0) & (X[:, i_lat] < 25.0))
    dead = (X[:, i_prec] < 0.5) & (X[:, i_lat] < 8.5) & (X[:, i_m4] < 15.0) & (X[:, i_cold] < 2.0)
    aux = (X[:, i_aux] > 0.5) & (X[:, i_lat] >= 42.0) & (X[:, i_lat] < 74.0)
    ot = (X[:, i_ot] > 0.5) & (X[:, i_lat] >= 35.0)
    gate = np.where(shut, 0.01, np.where(dead, 0.36, np.where(aux, 0.68, np.where(ot, 1.20, 1.0))))
    return np.clip(score * gate, 0.0, 1.0)


def fuse_quad(p_tab: np.ndarray, p_zoo: np.ndarray, p_rm: np.ndarray, p_tcn: np.ndarray, p_pat: np.ndarray, X: np.ndarray):
    """Hybrid linear + geometric mean across all 4 distinct AI paradigms."""
    p1 = np.clip(0.55 * p_tab + 0.45 * p_zoo, 1e-4, 0.999)
    p2 = np.clip(p_rm, 1e-4, 0.999)
    p3 = np.clip(p_tcn, 1e-4, 0.999)
    p4 = np.clip(p_pat, 1e-4, 0.999)
    lin = 0.38 * p1 + 0.14 * p2 + 0.24 * p3 + 0.24 * p4
    geo = (p1 ** 0.38) * (p2 ** 0.14) * (p3 ** 0.24) * (p4 ** 0.24)
    return apply_physical_gate(0.58 * lin + 0.42 * geo, X)


def main() -> None:
    times, usage, telemetry = load_full_telemetry()
    t_to_i = {t: i for i, t in enumerate(times)}
    base_mat = build_causal_base_matrix(times, usage, telemetry)
    tcn_npz = load_tcn_scores()
    pat_npz = load_patch_preds()
    assert pat_npz is not None, "Run patch_furnace_transformer.py first!"

    # === 1. LOCKED HOLDOUT (Nov-Dec 2018) ===
    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    th_ho = float(np.quantile(usage[:tr_end], 0.95, method="inverted_cdf"))
    fm = with_fold_priors(base_mat, times, usage, tr_end, th_ho)
    tr_r, _ = build_period(times, usage, th_ho, 0, tr_end)
    va_r, va_ev = build_period(times, usage, th_ho, tr_end, val_end)
    te_r, te_ev = build_period(times, usage, th_ho, val_end, len(times))
    val_days = (VALIDATION_END - TRAIN_END).days
    test_days = (datetime(2019, 1, 1) - VALIDATION_END).days

    itr, iva, ite = row_indices(tr_r, t_to_i), row_indices(va_r, t_to_i), row_indices(te_r, t_to_i)
    y_tr, y_va, y_te = labels(tr_r), labels(va_r), labels(te_r)

    models = fit_ensemble(fm[itr], y_tr, lead_labels(tr_r),
                          compute_sustained_floor(usage, tr_end)[itr],
                          compute_next1h_max(usage, tr_end)[itr], th_ho)
    zoo = fit_gbdt_zoo(fm[itr], y_tr)

    p_tab_va, _ = score_ensemble(models, fm[iva], th_ho)
    p_tab_te, _ = score_ensemble(models, fm[ite], th_ho)
    p_zoo_va, zoo_va_parts = score_gbdt_zoo(zoo, fm[iva])
    p_zoo_te, zoo_te_parts = score_gbdt_zoo(zoo, fm[ite])
    p_zoo_va_g = apply_physical_gate(p_zoo_va, fm[iva])
    p_zoo_te_g = apply_physical_gate(p_zoo_te, fm[ite])

    rm_va, rm_va_parts = load_rm_v4_enhanced("validation", va_r)
    rm_te, rm_te_parts = load_rm_v4_enhanced("test", te_r)
    tcn_va = extract_tcn_blend(tcn_npz, "holdout_val", th_ho)
    tcn_te = extract_tcn_blend(tcn_npz, "holdout_test", th_ho)
    pat_va = extract_patch_blend(pat_npz, "holdout_val", th_ho)
    pat_te = extract_patch_blend(pat_npz, "holdout_test", th_ho)

    # Individual model family holdout PR-AUC leaderboard
    indiv = {}
    for nm, sc_va, sc_te in (
        ("XGBoost 3.5 (72-Feat)", apply_physical_gate(zoo_va_parts["xgb"], fm[iva]), apply_physical_gate(zoo_te_parts["xgb"], fm[ite])),
        ("LightGBM 4.7 (72-Feat)", apply_physical_gate(zoo_va_parts["lgb"], fm[iva]), apply_physical_gate(zoo_te_parts["lgb"], fm[ite])),
        ("ExtraTrees (72-Feat)", apply_physical_gate(zoo_va_parts["et"], fm[iva]), apply_physical_gate(zoo_te_parts["et"], fm[ite])),
        ("Native RapidMiner v4 Suite", apply_physical_gate(rm_va, fm[iva]), apply_physical_gate(rm_te, fm[ite])),
        ("ChronosSteelNet v2 (rFFT TCN-Attn)", apply_physical_gate(tcn_va, fm[iva]), apply_physical_gate(tcn_te, fm[ite])),
        ("PatchFurnaceTransformer v4 (RoPE+FiLM)", apply_physical_gate(pat_va, fm[iva]), apply_physical_gate(pat_te, fm[ite])),
    ):
        attach_scores(va_r, "_iv", sc_va)
        attach_scores(te_r, "_iv", sc_te)
        c3, _ = select_tier_cutoff(va_r, va_ev, "_iv", val_days, 1.46)
        m3 = evaluate(te_r, te_ev, "_iv", c3, test_days)
        indiv[nm] = {
            "holdout_ap": round(float(average_precision_score(y_te, sc_te)), 4),
            "holdout_roc_auc": round(float(roc_auc_score(y_te, sc_te)), 4),
            "tier3_hits": m3["events_detected"],
            "tier3_precision": m3["alert_precision"],
            "tier3_fa_per_day": m3["false_alerts_per_day"],
        }

    # 5-Step Quad-Paradigm Ablation Ladder
    s_tab_va, s_tab_te = p_tab_va, p_tab_te
    s_zoo_va = apply_physical_gate(0.55 * p_tab_va + 0.45 * p_zoo_va, fm[iva])
    s_zoo_te = apply_physical_gate(0.55 * p_tab_te + 0.45 * p_zoo_te, fm[ite])
    s_rm_va = apply_physical_gate(0.65 * s_zoo_va + 0.35 * rm_va, fm[iva])
    s_rm_te = apply_physical_gate(0.65 * s_zoo_te + 0.35 * rm_te, fm[ite])
    s_tcn_va = apply_physical_gate(0.56 * s_rm_va + 0.44 * tcn_va, fm[iva])
    s_tcn_te = apply_physical_gate(0.56 * s_rm_te + 0.44 * tcn_te, fm[ite])
    quad_va = fuse_quad(p_tab_va, p_zoo_va, rm_va, tcn_va, pat_va, fm[iva])
    quad_te = fuse_quad(p_tab_te, p_zoo_te, rm_te, tcn_te, pat_te, fm[ite])

    ablation_v4 = []
    for name, sva, ste in (
        ("1. Physics + Dual-Horizon Bayes (72-Feat)", s_tab_va, s_tab_te),
        ("2. + XGBoost 3.5 + LightGBM 4.7 + ExtraTrees Zoo", s_zoo_va, s_zoo_te),
        ("3. + Native Siemens RapidMiner v4 Suite (Stages 00–04)", s_rm_va, s_rm_te),
        ("4. + GPU ChronosSteelNet v2 (rFFT TCN-Attention)", s_tcn_va, s_tcn_te),
        ("5. Full Quad-Paradigm v4 (+ PatchFurnaceTransformer)", quad_va, quad_te),
    ):
        attach_scores(va_r, "_ab", sva)
        attach_scores(te_r, "_ab", ste)
        c2, _ = select_tier_cutoff(va_r, va_ev, "_ab", val_days, 0.90)
        c3, _ = select_tier_cutoff(va_r, va_ev, "_ab", val_days, 1.46)
        m2 = evaluate(te_r, te_ev, "_ab", c2, test_days)
        m3 = evaluate(te_r, te_ev, "_ab", c3, test_days)
        ablation_v4.append({
            "stage": name,
            "holdout_ap": round(float(average_precision_score(y_te, ste)), 4),
            "holdout_roc_auc": round(float(roc_auc_score(y_te, ste)), 4),
            "tier2_hits": m2["events_detected"],
            "tier2_precision": m2["alert_precision"],
            "tier3_hits": m3["events_detected"],
            "tier3_early30": sum(m3["lead_minutes"][str(k)] for k in (30, 45, 60)),
            "tier3_precision": m3["alert_precision"],
            "tier3_fa_per_day": m3["false_alerts_per_day"],
        })

    attach_scores(va_r, "quad", quad_va)
    attach_scores(te_r, "quad", quad_te)
    ho_tiers = {}
    ho_t3_hits = set()
    for key, lbl, apd in TIERS:
        cut, vm = select_tier_cutoff(va_r, va_ev, "quad", val_days, apd)
        trc = []
        hm = evaluate(te_r, te_ev, "quad", cut, test_days, trace=trc)
        if key == "tier3_early_watch":
            ho_t3_hits = {a["onset_time"] for a in trc if a["onset_time"]}
        ho_tiers[key] = {"label": lbl, "cutoff": round(float(cut), 5), "holdout": hm}

    # OOF Platt calibration on validation -> holdout
    va_rmp = np.asarray([float(r["ramp_15m_kwh"]) for r in va_r], dtype=float)
    te_rmp = np.asarray([float(r["ramp_15m_kwh"]) for r in te_r], dtype=float)
    pl_ch = fit_platt_calibrator(quad_va, y_va, is_prob=True)
    pl_sr = fit_platt_calibrator(va_rmp, y_va, is_prob=False)
    ho_p_cal = apply_platt_calibrator(quad_te, pl_ch)
    ho_r_cal = apply_platt_calibrator(te_rmp, pl_sr)

    # Sudden-rise holdout hit vector
    eval_base = json.loads(Path("results/evaluation.json").read_text(encoding="utf-8"))
    sr_trc_ho = []
    evaluate(te_r, te_ev, "ramp_15m_kwh", eval_base["thresholds"]["ramp_15m_kwh"], test_days, trace=sr_trc_ho)
    sr_ho_hits = {a["onset_time"] for a in sr_trc_ho if a["onset_time"]}

    # === 2. 6-MONTH WALK-FORWARD (May-Oct 2018) ===
    nat_wf = json.loads(Path("results/native_lead_time.json").read_text(encoding="utf-8"))
    wf_folds = []
    pooled_days, pooled_y, pooled_sc, pooled_rmp, pooled_pc, pooled_rc = [], [], [], [], [], []
    pooled_q_hits, pooled_sr_hits = [], []

    for m, nat_f in zip(MONTHS, nat_wf["folds"], strict=True):
        tr_p, cal_p, sc_p, th_m = fold_periods(times, usage, m)
        tr_m, _, _, cal_start = tr_p
        cal_m, cal_ev, _, sc_start = cal_p
        sc_m, sc_ev, _, sc_end = sc_p
        cal_days = (sc_start - cal_start).days
        sc_days = (sc_end - sc_start).days
        c_idx = times.index(cal_start)
        fm_m = with_fold_priors(base_mat, times, usage, c_idx, th_m)
        it_m, ic_m, is_m = row_indices(tr_m, t_to_i), row_indices(cal_m, t_to_i), row_indices(sc_m, t_to_i)
        y_tm, y_cm = labels(tr_m), labels(cal_m)

        mdl_m = fit_ensemble(fm_m[it_m], y_tm, lead_labels(tr_m),
                             compute_sustained_floor(usage, c_idx)[it_m],
                             compute_next1h_max(usage, c_idx)[it_m], th_m)
        zoo_m = fit_gbdt_zoo(fm_m[it_m], y_tm)
        pt_c, _ = score_ensemble(mdl_m, fm_m[ic_m], th_m)
        pt_s, _ = score_ensemble(mdl_m, fm_m[is_m], th_m)
        pz_c, _ = score_gbdt_zoo(zoo_m, fm_m[ic_m])
        pz_s, _ = score_gbdt_zoo(zoo_m, fm_m[is_m])
        rm_c = load_native_wf64(m, "cal", cal_m)
        rm_s = load_native_wf64(m, "score", sc_m)
        tcn_c = extract_tcn_blend(tcn_npz, f"m{m:02d}_cal", th_m)
        tcn_s = extract_tcn_blend(tcn_npz, f"m{m:02d}_score", th_m)
        pat_c = extract_patch_blend(pat_npz, f"m{m:02d}_cal", th_m)
        pat_s = extract_patch_blend(pat_npz, f"m{m:02d}_score", th_m)

        # Exact timestamp alignment if float32 quantile threshold differed by ~1e-5 from float64
        if len(pat_c) != len(cal_m):
            th_f32 = float(np.quantile(np.asarray(usage[:c_idx], dtype=np.float32), 0.95, method="inverted_cdf"))
            cal_f32, _ = build_period(times, usage, th_f32, c_idx, times.index(sc_start))
            pmap = {r["issue_time"]: float(v) for r, v in zip(cal_f32, pat_c, strict=True)}
            pat_c = np.asarray([pmap[r["issue_time"]] for r in cal_m], dtype=float)
        if len(pat_s) != len(sc_m):
            th_f32 = float(np.quantile(np.asarray(usage[:c_idx], dtype=np.float32), 0.95, method="inverted_cdf"))
            sc_f32, _ = build_period(times, usage, th_f32, times.index(sc_start), times.index(sc_end))
            pmap = {r["issue_time"]: float(v) for r, v in zip(sc_f32, pat_s, strict=True)}
            pat_s = np.asarray([pmap[r["issue_time"]] for r in sc_m], dtype=float)

        q_c = fuse_quad(pt_c, pz_c, rm_c, tcn_c, pat_c, fm_m[ic_m])
        q_s = fuse_quad(pt_s, pz_s, rm_s, tcn_s, pat_s, fm_m[is_m])
        attach_scores(cal_m, "q", q_c)
        attach_scores(sc_m, "q", q_s)

        # Hierarchical Empirical-Bayes OOF calibration (strictly < scoring month start!)
        # Prevents single-month cutoff collapse during low-event summer months.
        prev_oof_pack = None
        oof_split_dt = datetime(2018, m - 2, 1)
        if oof_split_dt > datetime(2018, 2, 15):
            oof_idx = times.index(oof_split_dt)
            sub_th = float(np.quantile(usage[:oof_idx], 0.95, method="inverted_cdf"))
            sub_fm = with_fold_priors(base_mat, times, usage, oof_idx, sub_th)
            sub_tr, _ = build_period(times, usage, sub_th, 0, oof_idx)
            oof_r, oof_ev = build_period(times, usage, sub_th, oof_idx, c_idx)
            isub, ioof = row_indices(sub_tr, t_to_i), row_indices(oof_r, t_to_i)
            sub_mdl = fit_ensemble(sub_fm[isub], labels(sub_tr), lead_labels(sub_tr),
                                   compute_sustained_floor(usage, oof_idx)[isub],
                                   compute_next1h_max(usage, oof_idx)[isub], sub_th)
            sub_sc, _ = score_ensemble(sub_mdl, sub_fm[ioof], sub_th)
            attach_scores(oof_r, "q", sub_sc)
            prev_oof_pack = (oof_r, oof_ev, (cal_start - oof_split_dt).days)

        c3_m, _ = select_walk_forward_cutoff(prev_oof_pack, (cal_m, cal_ev, cal_days), "q", 1.46)
        trc_m = []
        ev_m = evaluate(sc_m, sc_ev, "q", c3_m, sc_days, trace=trc_m)
        q_hits_m = {a["onset_time"] for a in trc_m if a["onset_time"]}

        sr_trc_m = []
        evaluate(sc_m, sc_ev, "ramp_15m_kwh", nat_f["policies"]["original_sudden_rise"]["cutoff"], sc_days, trace=sr_trc_m)
        sr_hits_m = {a["onset_time"] for a in sr_trc_m if a["onset_time"]}
        for ev in sorted(sc_ev):
            pooled_q_hits.append(ev in q_hits_m)
            pooled_sr_hits.append(ev in sr_hits_m)

        cm_rmp = np.asarray([float(r["ramp_15m_kwh"]) for r in cal_m], dtype=float)
        sm_rmp = np.asarray([float(r["ramp_15m_kwh"]) for r in sc_m], dtype=float)
        p_cm = fit_platt_calibrator(q_c, y_cm, is_prob=True)
        p_rm = fit_platt_calibrator(cm_rmp, y_cm, is_prob=False)
        pooled_days.extend([r["issue_time"][:10] for r in sc_m])
        pooled_y.extend([1 if r["peak_within_hour"] == "yes" else 0 for r in sc_m])
        pooled_sc.extend(q_s.tolist())
        pooled_rmp.extend(sm_rmp.tolist())
        pooled_pc.extend(apply_platt_calibrator(q_s, p_cm).tolist())
        pooled_rc.extend(apply_platt_calibrator(sm_rmp, p_rm).tolist())

        wf_folds.append({"month": sc_start.strftime("%Y-%m"), "events": len(sc_ev), "tier3": ev_m})

    # Append holdout to pooled 40 peaks / 245 days
    for ev in sorted(te_ev):
        pooled_q_hits.append(ev in ho_t3_hits)
        pooled_sr_hits.append(ev in sr_ho_hits)
    pooled_days.extend([r["issue_time"][:10] for r in te_r])
    pooled_y.extend([1 if r["peak_within_hour"] == "yes" else 0 for r in te_r])
    pooled_sc.extend(quad_te.tolist())
    pooled_rmp.extend(te_rmp.tolist())
    pooled_pc.extend(ho_p_cal.tolist())
    pooled_rc.extend(ho_r_cal.tolist())

    p_y = np.asarray(pooled_y, dtype=int)
    p_sc = np.asarray(pooled_sc, dtype=float)
    p_rmp = np.asarray(pooled_rmp, dtype=float)
    mcn = mcnemar_exact(pooled_q_hits, pooled_sr_hits)
    ap_boot = paired_ap_bootstrap(pooled_days, p_y, p_sc, p_rmp, n_boot=2500)
    murphy = murphy_elementary_scores(p_y, np.asarray(pooled_pc), np.asarray(pooled_rc))

    # Holiday curtailment FA check
    hol_fa = sum(
        1 for r, sv in zip(te_r, quad_te, strict=True)
        if sv >= ho_tiers["tier3_early_watch"]["cutoff"]
        and r["issue_time"] >= "2018-12-20"
        and fm[t_to_i[datetime.fromisoformat(r["issue_time"])], ADVANCED_FEATURES.index("max_24h_kwh")] < 45.0
    )

    out = {
        "architecture": "CHRONOS-STEEL v4 Quad-Paradigm Meta-Architecture",
        "individual_model_holdout_leaderboard": indiv,
        "ablation_ladder_5step": ablation_v4,
        "holdout_tiers": ho_tiers,
        "holdout_pr_auc": round(float(average_precision_score(y_te, quad_te)), 4),
        "holdout_roc_auc": round(float(roc_auc_score(y_te, quad_te)), 4),
        "holdout_brier_calibrated": round(float(brier_score_loss(y_te, ho_p_cal)), 5),
        "walk_forward_folds": wf_folds,
        "walk_forward_tier3_totals": {
            "events_detected": sum(f["tier3"]["events_detected"] for f in wf_folds),
            "eligible_events": sum(f["events"] for f in wf_folds),
            "early_hits": sum(sum(f["tier3"]["lead_minutes"][str(k)] for k in (30, 45, 60)) for f in wf_folds),
            "alerts": sum(f["tier3"]["alerts"] for f in wf_folds),
            "false_alerts": sum(f["tier3"]["alerts"] - f["tier3"]["events_detected"] for f in wf_folds),
            "false_alerts_per_day": round(sum(f["tier3"]["alerts"] - f["tier3"]["events_detected"] for f in wf_folds) / 184.0, 4),
        },
        "pooled_40_peak_mcnemar_vs_sudden_rise": {
            "total_oos_peaks": len(pooled_q_hits),
            "chronos_v4_catches": sum(pooled_q_hits),
            "sudden_rise_catches": sum(pooled_sr_hits),
            **mcn,
        },
        "pooled_245_day_ap_bootstrap": ap_boot,
        "murphy_dominance": murphy,
        "murphy_pass_count": sum(1 for r in murphy if r["chronos_dominates"]),
        "holiday_curtailment_false_alerts": int(hol_fa),
    }
    Path("results/quad_paradigm_v4.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("=== CHRONOS-STEEL v4 QUAD-PARADIGM HOLDOUT ===")
    print("AP:", out["holdout_pr_auc"], "| ROC-AUC:", out["holdout_roc_auc"], "| Brier:", out["holdout_brier_calibrated"])
    print("Tiers:", json.dumps({k: v["holdout"] for k, v in ho_tiers.items()}, indent=2))
    print("5-Step Ablation:", json.dumps(ablation_v4, indent=2))
    print("Individual Leaderboard:", json.dumps(indiv, indent=2))
    print("WF Tier3:", out["walk_forward_tier3_totals"])
    print("Pooled 40-Peak McNemar:", out["pooled_40_peak_mcnemar_vs_sudden_rise"])
    print("Pooled 245-d AP:", ap_boot)
    print(f"Murphy Dominance: {out['murphy_pass_count']}/{len(murphy)} | Holiday FAs: {hol_fa}")


if __name__ == "__main__":
    main()
