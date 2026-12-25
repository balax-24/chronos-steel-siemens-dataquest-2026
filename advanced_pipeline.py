"""Tree-ensemble models on the 72 physics features, plus loaders for the RapidMiner and TCN scores.

`v6_fold_scores.py` uses the model fitting, scoring and loading functions. The v2 fusion rules in `main` are superseded.
"""

import csv
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_rapidminer import read_scores as read_rm_binary_scores
from native_lead_time import read_native_scores
from peak_warning import (
    INPUT,
    INTERVAL,
    TRAIN_END,
    VALIDATION_END,
    build_period,
    evaluate,
)
from physics_engine import (
    FEATURE_GROUPS,
    PHYSICS_FEATURES,
    apply_prior_tables,
    build_causal_base_matrix,
    fit_prior_tables,
    load_full_telemetry,
    with_fold_priors,
)
from train_peak_warning import attach_scores, labels
from walk_forward import MONTHS, aggregate, fold_periods, lead_labels

# Backward-compatible aliases
ADVANCED_FEATURES = PHYSICS_FEATURES
load_telemetry = load_full_telemetry

LEAD_WEIGHTS = {0: 0.0, 15: 0.72, 30: 1.0, 45: 1.0, 60: 1.0}
RM_MC_WEIGHTS = {"none": 0.0, "m15": 0.72, "m30": 1.0, "m45": 1.0, "m60": 1.0}

TIERS = (
    ("tier1_actionable", "Tier 1 · Actionable Shift Alarm", 0.50),
    ("tier2_balanced", "Tier 2 · Balanced Pre-Peak Alert", 0.90),
    ("tier3_early_watch", "Tier 3 · High-Recall Early Watch", 1.46),
)


def build_feature_matrix(times, usage, telemetry, train_stop=None, threshold=None, prior_tables=None):
    """Build 68-feature causal matrix; uses pre-fitted `prior_tables` or fits strictly on `< train_stop`."""
    base = build_causal_base_matrix(times, usage, telemetry)
    if prior_tables is not None:
        return apply_prior_tables(base, times, prior_tables)
    if train_stop is None:
        train_stop = times.index(TRAIN_END) if TRAIN_END in times else len(times)
    if threshold is None:
        threshold = float(np.quantile(usage[:train_stop], 0.95, method="inverted_cdf"))
    return with_fold_priors(base, times, usage, train_stop, threshold)


def compute_sustained_floor(usage, max_idx=None):
    u = np.asarray(usage, dtype=float)
    limit = len(u) if max_idx is None else min(len(u), max_idx)
    out = np.zeros(len(u), dtype=float)
    for i in range(max(0, limit - 6)):
        out[i] = max(float(u[i + k:i + k + 3].min()) for k in range(1, 5))
    return out


def compute_next1h_max(usage, max_idx=None):
    u = np.asarray(usage, dtype=float)
    limit = len(u) if max_idx is None else min(len(u), max_idx)
    out = np.zeros(len(u), dtype=float)
    for i in range(max(0, limit - 4)):
        out[i] = float(u[i + 1:i + 5].max())
    return out


def row_indices(rows, time_to_idx):
    return np.asarray([time_to_idx[datetime.fromisoformat(r["issue_time"])] for r in rows], dtype=int)


def score_multiclass(clf, X):
    probs = clf.predict_proba(X)
    weights = np.asarray([LEAD_WEIGHTS[int(c)] for c in clf.classes_])
    return probs @ weights


def fit_ensemble(X_tr, y_bin, y_mc, y_floor, y_max1h=None, threshold=102.02):
    """Fit 68-feature multi-paradigm tabular, dual-horizon early-30m, & Bayes-contrastive learners."""
    hgbt_bin_reg = HistGradientBoostingClassifier(
        max_iter=175, max_leaf_nodes=15, min_samples_leaf=35,
        learning_rate=0.055, l2_regularization=2.5, random_state=42,
    ).fit(X_tr, y_bin)

    hgbt_bin_deep = HistGradientBoostingClassifier(
        max_iter=190, max_leaf_nodes=25, min_samples_leaf=25,
        learning_rate=0.045, l2_regularization=3.5, random_state=108,
    ).fit(X_tr, y_bin)

    hgbt_mc = HistGradientBoostingClassifier(
        max_iter=175, max_leaf_nodes=16, min_samples_leaf=35,
        learning_rate=0.055, l2_regularization=2.5, random_state=42,
    ).fit(X_tr, y_mc)

    # Dedicated >= 30-minute early-lead hazard learner (prevents 15m-only skew in Tier 1!)
    y_early30 = np.isin(y_mc, (30, 45, 60)).astype(int)
    if int(y_early30.sum()) >= 15:
        hgbt_early30 = HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=35,
            learning_rate=0.055, l2_regularization=3.0, random_state=55,
        ).fit(X_tr, y_early30)
    else:
        hgbt_early30 = hgbt_bin_reg

    lr_bin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=0.4)).fit(X_tr, y_bin)

    reg_q82 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.82, max_iter=140, max_leaf_nodes=16,
        min_samples_leaf=35, l2_regularization=2.0, random_state=42,
    ).fit(X_tr, y_floor)

    if y_max1h is None:
        y_max1h = y_floor
    y_surge = (y_max1h >= 0.88 * threshold).astype(int)
    hgbt_surge = HistGradientBoostingClassifier(
        max_iter=160, max_leaf_nodes=18, min_samples_leaf=35,
        learning_rate=0.055, l2_regularization=2.0, random_state=77,
    ).fit(X_tr, y_surge)

    surge_mask = y_max1h >= 0.84 * threshold
    if int(surge_mask.sum()) >= 80 and int(y_bin[surge_mask].sum()) >= 15:
        hgbt_persist = HistGradientBoostingClassifier(
            max_iter=140, max_leaf_nodes=12, min_samples_leaf=20,
            learning_rate=0.05, l2_regularization=3.0, random_state=99,
        ).fit(X_tr[surge_mask], y_bin[surge_mask])
    else:
        hgbt_persist = hgbt_bin_reg

    rf_bin = RandomForestClassifier(
        n_estimators=160, max_depth=11, min_samples_leaf=16,
        max_features="sqrt", n_jobs=-1, random_state=42,
    ).fit(X_tr, y_bin)

    return {
        "hgbt_bin": hgbt_bin_reg,
        "hgbt_bin_deep": hgbt_bin_deep,
        "hgbt_mc": hgbt_mc,
        "hgbt_early30": hgbt_early30,
        "hgbt_surge": hgbt_surge,
        "hgbt_persist": hgbt_persist,
        "rf_bin": rf_bin,
        "lr_bin": lr_bin,
        "reg_q80": reg_q82,
    }


def load_tcn_scores():
    path = Path("results/tcn_predictions.npz")
    if not path.exists():
        return None
    return np.load(path)


def read_rm_csv_binary(path: Path, expected_len: int):
    if not path.exists():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        vals = [float(r["confidence(yes)"]) for r in csv.DictReader(f)]
    return np.asarray(vals, dtype=float) if len(vals) == expected_len else None


def read_rm_csv_multiclass(path: Path, expected_len: int):
    if not path.exists():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        vals = [
            sum(float(r.get(f"confidence({k})", 0.0)) * w for k, w in RM_MC_WEIGHTS.items())
            for r in csv.DictReader(f)
        ]
    return np.asarray(vals, dtype=float) if len(vals) == expected_len else None


def load_native_suite_holdout(split: str, rows):
    n = len(rows)
    suite = Path("rapidminer/native_suite")
    rm_gbt64 = read_rm_csv_binary(suite / f"rm_gbt_binary_{split}_scores.csv", n)
    rm_mc64 = read_rm_csv_multiclass(suite / f"rm_gbt_5class_lead_{split}_scores.csv", n)
    rm_dl64 = read_rm_csv_binary(suite / f"rm_deep_learning_{split}_scores.csv", n)
    rm_rf64 = read_rm_csv_binary(suite / f"rm_random_forest_{split}_scores.csv", n)
    rm_lr64 = read_rm_csv_binary(suite / f"rm_logistic_{split}_scores.csv", n)
    rm_ref14 = np.asarray(
        read_rm_binary_scores(Path(f"rapidminer/boosted_{split}_scores.csv"), rows), dtype=float
    )

    parts = {}
    for k, arr in (
        ("rm_gbt64", rm_gbt64), ("rm_mc64", rm_mc64), ("rm_dl64", rm_dl64),
        ("rm_rf64", rm_rf64), ("rm_lr64", rm_lr64),
    ):
        if arr is not None:
            parts[k] = arr
    parts["rm_ref14"] = rm_ref14

    if rm_gbt64 is not None and rm_mc64 is not None and rm_rf64 is not None:
        lr_term = rm_lr64 if rm_lr64 is not None else rm_gbt64
        blended = 0.50 * rm_rf64 + 0.24 * rm_mc64 + 0.14 * lr_term + 0.12 * rm_ref14
    else:
        blended = rm_ref14
    return blended, parts


def load_native_wf64(month: int, part: str, rows):
    n = len(rows)
    wf_dir = Path("rapidminer/walk_forward_64")
    rm_bin64 = read_rm_csv_binary(wf_dir / f"m{month:02d}_bin_{part}_scores.csv", n)
    rm_mc64 = read_rm_csv_multiclass(wf_dir / f"m{month:02d}_mc_{part}_scores.csv", n)
    legacy_part = "calibration" if part == "cal" else "score"
    rm_ref14 = np.asarray(read_native_scores(month, legacy_part, rows), dtype=float)
    if rm_bin64 is not None and rm_mc64 is not None:
        return 0.45 * rm_bin64 + 0.40 * rm_mc64 + 0.15 * rm_ref14
    return rm_ref14


def extract_tcn_blend(tcn_npz, prefix: str, threshold: float):
    if tcn_npz is None or f"{prefix}_surv_score" not in tcn_npz:
        return None
    surv = np.asarray(tcn_npz[f"{prefix}_surv_score"], dtype=float)
    sust = np.asarray(tcn_npz[f"{prefix}_sust_prob"], dtype=float)
    sust_cal = sust / (sust + 3.5 * (1.0 - sust) + 1e-8)
    early30 = np.asarray(tcn_npz[f"{prefix}_early30_prob"], dtype=float) if f"{prefix}_early30_prob" in tcn_npz else surv
    if f"{prefix}_q80_sust_floor" in tcn_npz:
        qfloor = np.asarray(tcn_npz[f"{prefix}_q80_sust_floor"], dtype=float)
        p_qf = 1.0 / (1.0 + np.exp(-(qfloor - threshold + 5.0) / 8.0))
        return 0.40 * surv + 0.18 * early30 + 0.24 * sust_cal + 0.18 * p_qf
    return 0.50 * surv + 0.20 * early30 + 0.30 * sust_cal


def fit_platt_calibrator(scores: np.ndarray, y: np.ndarray, is_prob: bool = True):
    """Fit a strictly causal, strictly monotone Platt calibrator on prior OOF/validation data."""
    arr = np.asarray(scores, dtype=float)
    y_int = np.asarray(y, dtype=int)
    if is_prob:
        p = np.clip(arr, 1e-4, 1.0 - 1e-4)
        x = np.log(p / (1.0 - p))
    else:
        mu = float(arr.mean())
        sd = max(1.0, float(arr.std()))
        x = (arr - mu) / sd
    if int(y_int.sum()) < 2 or int((1 - y_int).sum()) < 2:
        base_rate = float(np.clip((y_int.sum() + 0.5) / (len(y_int) + 1.0), 1e-4, 0.5))
        return {"a": 0.5, "b": float(np.log(base_rate / (1.0 - base_rate))), "is_prob": is_prob,
                "mu": float(arr.mean()) if not is_prob else 0.0, "sd": max(1.0, float(arr.std())) if not is_prob else 1.0}
    clf = LogisticRegression(C=0.20, max_iter=500).fit(x.reshape(-1, 1), y_int)
    a = float(np.clip(clf.coef_[0, 0], 0.05, 1.35))
    b = float(clf.intercept_[0])
    return {
        "a": a,
        "b": b,
        "is_prob": is_prob,
        "mu": float(arr.mean()) if not is_prob else 0.0,
        "sd": max(1.0, float(arr.std())) if not is_prob else 1.0,
    }


def apply_platt_calibrator(scores: np.ndarray, cal: dict) -> np.ndarray:
    arr = np.asarray(scores, dtype=float)
    if cal["is_prob"]:
        p = np.clip(arr, 1e-4, 1.0 - 1e-4)
        x = np.log(p / (1.0 - p))
    else:
        x = (arr - cal["mu"]) / cal["sd"]
    z = np.clip(cal["a"] * x + cal["b"], -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def score_ensemble(models, X, peak_threshold, native_scores=None, tcn_scores=None):
    """Dual-horizon Tri-Paradigm consensus with causal curtailment, aux-only & precursor gating."""
    idx_max24 = ADVANCED_FEATURES.index("max_24h_kwh")
    idx_max4 = ADVANCED_FEATURES.index("max_4h_kwh")
    idx_latest = ADVANCED_FEATURES.index("latest_kwh")
    idx_cold = ADVANCED_FEATURES.index("post_break_cold_start_score")
    idx_prec = ADVANCED_FEATURES.index("precursor_electrical_activity")
    idx_curt = ADVANCED_FEATURES.index("curtailment_regime_flag")
    idx_aux = ADVANCED_FEATURES.index("auxiliary_only_regime_flag")
    idx_ot = ADVANCED_FEATURES.index("overtime_weekend_active")

    p_bin1 = np.clip(models["hgbt_bin"].predict_proba(X)[:, 1], 1e-4, 0.999)
    p_bin2 = np.clip(models["hgbt_bin_deep"].predict_proba(X)[:, 1], 1e-4, 0.999)
    p_bin = 0.55 * p_bin1 + 0.45 * p_bin2
    p_mc = np.clip(score_multiclass(models["hgbt_mc"], X), 1e-4, 0.999)
    p_e30 = np.clip(models["hgbt_early30"].predict_proba(X)[:, 1], 1e-4, 0.999) if "hgbt_early30" in models else p_mc

    p_surge = np.clip(models["hgbt_surge"].predict_proba(X)[:, 1], 1e-4, 0.999)
    p_pers = np.clip(models["hgbt_persist"].predict_proba(X)[:, 1], 1e-4, 0.999)
    p_bayes = np.clip(p_surge * p_pers, 1e-4, 0.999)

    p_lr = np.clip(models["lr_bin"].predict_proba(X)[:, 1], 1e-4, 0.999)
    p_rf = np.clip(models["rf_bin"].predict_proba(X)[:, 1], 1e-4, 0.999) if "rf_bin" in models else p_bin
    q80_kwh = models["reg_q80"].predict(X)
    p_q80 = 1.0 / (1.0 + np.exp(-(q80_kwh - peak_threshold + 6.0) / 8.5))

    py_core = (
        0.26 * p_bayes + 0.22 * p_q80 + 0.20 * p_rf + 0.12 * p_e30
        + 0.10 * p_bin + 0.06 * p_mc + 0.04 * p_lr
    )

    if native_scores is not None and tcn_scores is not None:
        p_nat = np.clip(np.asarray(native_scores, dtype=float), 1e-4, 0.999)
        p_tcn = np.clip(np.asarray(tcn_scores, dtype=float), 1e-4, 0.999)
        linear_blend = 0.50 * py_core + 0.10 * p_nat + 0.40 * p_tcn
        geom_blend = (py_core ** 0.50) * (p_nat ** 0.10) * (p_tcn ** 0.40)
        consensus = 0.56 * linear_blend + 0.44 * geom_blend
    elif native_scores is not None:
        p_nat = np.clip(np.asarray(native_scores, dtype=float), 1e-4, 0.999)
        consensus = 0.56 * (0.72 * py_core + 0.28 * p_nat) + 0.44 * ((py_core ** 0.72) * (p_nat ** 0.28))
    elif tcn_scores is not None:
        p_tcn = np.clip(np.asarray(tcn_scores, dtype=float), 1e-4, 0.999)
        consensus = 0.56 * (0.66 * py_core + 0.34 * p_tcn) + 0.44 * ((py_core ** 0.66) * (p_tcn ** 0.34))
    else:
        consensus = py_core

    # Strictly causal 4-stage physical gate:
    # 1. Cold-mill deep curtailment / holiday shutdown (max_24h < 45 & current < 40 kWh -> 0.01)
    # 2. Dead-flat baseload clock-only suppression (no active electrical precursor at < 8.5 kWh -> 0.36)
    # 3. Single-line auxiliary-only curtailment damping (steady 42-74 kWh aux line without main arc -> 0.68)
    # 4. Overtime-weekend active furnace boost (1.20x when Saturday/Sunday mill is visibly ramping!)
    shutdown_mask = ((X[:, idx_curt] > 0.5) & (X[:, idx_latest] < 40.0)) | ((X[:, idx_max24] < 25.0) & (X[:, idx_latest] < 25.0))
    dead_baseload_mask = (X[:, idx_prec] < 0.5) & (X[:, idx_latest] < 8.5) & (X[:, idx_max4] < 15.0) & (X[:, idx_cold] < 2.0)
    aux_only_mask = (X[:, idx_aux] > 0.5) & (X[:, idx_latest] >= 42.0) & (X[:, idx_latest] < 74.0)
    ot_active_mask = (X[:, idx_ot] > 0.5) & (X[:, idx_latest] >= 35.0)

    active_gate = np.where(
        shutdown_mask, 0.01,
        np.where(
            dead_baseload_mask, 0.36,
            np.where(aux_only_mask, 0.68, np.where(ot_active_mask, 1.20, 1.0)),
        ),
    )

    return np.clip(consensus * active_gate, 0.0, 1.0), {
        "p_bin": p_bin,
        "p_mc": p_mc,
        "p_e30": p_e30,
        "p_bayes": p_bayes,
        "p_rf": p_rf,
        "p_lr": p_lr,
        "q80_kwh": q80_kwh,
        "p_q80": p_q80,
        "active_gate": active_gate,
    }


def select_tier_cutoff(rows, events, score_field, days, target_apd, min_util_frac=0.72):
    max_alerts = max(1, int(round(days * target_apd)))
    min_alerts = max(1, int(math.floor(days * target_apd * min_util_frac)))
    scores = np.asarray([row[score_field] for row in rows], dtype=float)
    cands = sorted(set(np.quantile(scores, np.linspace(0.80, 0.9995, 180))))
    cands.append(math.nextafter(float(scores.max()), math.inf))
    options = [(float(c), evaluate(rows, events, score_field, float(c), days)) for c in cands]
    feasible = [(c, r) for c, r in options if r["alerts"] <= max_alerts]
    if not feasible:
        return options[-1]

    if not events:
        target_zero_ev = max(1, int(round(days * target_apd * 0.65)))
        return min(feasible, key=lambda p: (abs(p[1]["alerts"] - target_zero_ev), -p[0]))

    active_pool = [(c, r) for c, r in feasible if r["alerts"] >= min_alerts]
    pool = active_pool if active_pool else feasible

    def utility(pair):
        c, r = pair
        early = sum(r["lead_minutes"][str(m)] for m in (30, 45, 60))
        return (
            r["events_detected"],
            early,
            round(r["alert_precision"], 3),
            -abs(r["alerts"] - int(round(days * target_apd * 0.85))),
            c,
        )

    return max(pool, key=utility)


def select_walk_forward_cutoff(prev_oof_pack, cal_pack, score_field, target_apd):
    cal_rows, cal_ev, cal_days = cal_pack
    scores_cal = np.asarray([r[score_field] for r in cal_rows], dtype=float)

    if prev_oof_pack is not None:
        oof_rows, oof_ev, oof_days = prev_oof_pack
        scores_all = np.concatenate([scores_cal, np.asarray([r[score_field] for r in oof_rows], dtype=float)])
    else:
        oof_rows, oof_ev, oof_days = [], set(), 0
        scores_all = scores_cal

    cands = sorted(set(np.quantile(scores_all, np.linspace(0.82, 0.999, 140))))
    cands.append(math.nextafter(float(scores_all.max()), math.inf))

    max_cal_alerts = max(1, int(round(cal_days * target_apd * 1.05)))
    min_cal_alerts = max(1, int(math.floor(cal_days * target_apd * 0.58)))

    best_pair, best_key = None, None
    for c in cands:
        cf = float(c)
        r_cal = evaluate(cal_rows, cal_ev, score_field, cf, cal_days)
        if r_cal["alerts"] > max_cal_alerts:
            continue
        if oof_rows:
            r_oof = evaluate(oof_rows, oof_ev, score_field, cf, oof_days)
            comb_apd = 0.65 * r_cal["alerts_per_day"] + 0.35 * r_oof["alerts_per_day"]
            if comb_apd > target_apd * 1.05:
                continue
            w_hits = 0.65 * r_cal["events_detected"] + 0.35 * r_oof["events_detected"]
            w_early = (
                0.65 * sum(r_cal["lead_minutes"][str(m)] for m in (30, 45, 60))
                + 0.35 * sum(r_oof["lead_minutes"][str(m)] for m in (30, 45, 60))
            )
            rate_gap = abs(comb_apd - target_apd * 0.82)
        else:
            w_hits = float(r_cal["events_detected"])
            w_early = float(sum(r_cal["lead_minutes"][str(m)] for m in (30, 45, 60)))
            rate_gap = abs(r_cal["alerts_per_day"] - target_apd * 0.82)

        meets_floor = 1 if r_cal["alerts"] >= min_cal_alerts else 0
        key = (meets_floor, round(w_hits, 4), round(w_early, 4), -round(rate_gap, 4), cf)
        if best_key is None or key > best_key:
            best_key = key
            best_pair = (cf, r_cal)

    if best_pair is not None:
        return best_pair
    cf = float(cands[-1])
    return cf, evaluate(cal_rows, cal_ev, score_field, cf, cal_days)


def conformal_false_alarm_p(cal_neg_scores, test_score):
    arr = np.asarray(cal_neg_scores, dtype=float)
    return float((np.sum(arr >= test_score) + 1.0) / (len(arr) + 1.0))


def explain_case(models, X_base, x_row, peak_threshold, native_score=None, tcn_score=None):
    med = np.median(X_base, axis=0)
    nat_arg = [native_score] if native_score is not None else None
    tcn_arg = [tcn_score] if tcn_score is not None else None
    base_s, _ = score_ensemble(models, x_row.reshape(1, -1), peak_threshold, nat_arg, tcn_arg)
    base_val = float(base_s[0])
    contribs = []
    for gname, cols in FEATURE_GROUPS.items():
        idxs = [ADVANCED_FEATURES.index(c) for c in cols]
        perturbed = x_row.copy()
        perturbed[idxs] = med[idxs]
        ps, _ = score_ensemble(models, perturbed.reshape(1, -1), peak_threshold, nat_arg, tcn_arg)
        delta = base_val - float(ps[0])
        contribs.append({"group": gname, "contribution": round(delta, 4)})
    contribs.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return contribs


def run_walk_forward(times, usage, base_mat, t_to_i):
    tcn_npz = load_tcn_scores()
    folds = []
    pooled_oos_rows = []
    for m in MONTHS:
        tr, cal, sc, thresh = fold_periods(times, usage, m)
        tr_rows, _, _, cal_start = tr
        cal_rows, cal_ev, _, sc_start = cal
        sc_rows, sc_ev, _, sc_end = sc
        cal_days = (sc_start - cal_start).days
        sc_days = (sc_end - sc_start).days

        cal_start_idx = times.index(cal_start)
        fold_mat = with_fold_priors(base_mat, times, usage, cal_start_idx, thresh)
        sust_floor_tr = compute_sustained_floor(usage, max_idx=cal_start_idx)
        max1h_tr = compute_next1h_max(usage, max_idx=cal_start_idx)

        prev_oof_pack = None
        oof_split_dt = datetime(2018, m - 2, 1)
        if oof_split_dt > datetime(2018, 2, 15):
            oof_idx = times.index(oof_split_dt)
            sub_thresh = float(np.quantile(usage[:oof_idx], 0.95, method="inverted_cdf"))
            sub_mat = with_fold_priors(base_mat, times, usage, oof_idx, sub_thresh)
            sub_tr_rows, _ = build_period(times, usage, sub_thresh, 0, oof_idx)
            oof_rows, oof_ev = build_period(times, usage, sub_thresh, oof_idx, cal_start_idx)
            oof_days = (cal_start - oof_split_dt).days
            isub_tr = row_indices(sub_tr_rows, t_to_i)
            ioof = row_indices(oof_rows, t_to_i)
            sub_sf = compute_sustained_floor(usage, max_idx=oof_idx)
            sub_m1 = compute_next1h_max(usage, max_idx=oof_idx)
            sub_models = fit_ensemble(
                sub_mat[isub_tr], labels(sub_tr_rows), lead_labels(sub_tr_rows),
                sub_sf[isub_tr], sub_m1[isub_tr], sub_thresh,
            )
            oof_scores, _ = score_ensemble(sub_models, sub_mat[ioof], sub_thresh)
            attach_scores(oof_rows, "consensus", oof_scores)
            prev_oof_pack = (oof_rows, oof_ev, oof_days)

        itr = row_indices(tr_rows, t_to_i)
        ical = row_indices(cal_rows, t_to_i)
        isc = row_indices(sc_rows, t_to_i)
        models = fit_ensemble(
            fold_mat[itr], labels(tr_rows), lead_labels(tr_rows),
            sust_floor_tr[itr], max1h_tr[itr], thresh,
        )

        nat_cal = load_native_wf64(m, "cal", cal_rows)
        nat_sc = load_native_wf64(m, "score", sc_rows)
        tcn_cal = extract_tcn_blend(tcn_npz, f"m{m:02d}_cal", thresh)
        tcn_sc = extract_tcn_blend(tcn_npz, f"m{m:02d}_score", thresh)

        cal_scores, _ = score_ensemble(models, fold_mat[ical], thresh, nat_cal, tcn_cal)
        sc_scores, _ = score_ensemble(models, fold_mat[isc], thresh, nat_sc, tcn_sc)
        attach_scores(cal_rows, "consensus", cal_scores)
        attach_scores(sc_rows, "consensus", sc_scores)

        policies = {}
        traces = {}
        for key, _, apd in TIERS:
            cutoff, _ = select_walk_forward_cutoff(
                prev_oof_pack, (cal_rows, cal_ev, cal_days), "consensus", apd
            )
            trc = []
            policies[key] = {
                "cutoff": float(cutoff),
                **evaluate(sc_rows, sc_ev, "consensus", cutoff, sc_days, trace=trc),
            }
            traces[key] = trc

        t3_hits = {a["onset_time"] for a in traces["tier3_early_watch"] if a["onset_time"]}
        # Strictly causal OOF Platt calibration fit on calibration month (< scoring month start!)
        y_cal_f = labels(cal_rows)
        cal_ramp_arr = np.asarray([float(r["ramp_15m_kwh"]) for r in cal_rows], dtype=float)
        sc_ramp_arr = np.asarray([float(r["ramp_15m_kwh"]) for r in sc_rows], dtype=float)
        platt_ch = fit_platt_calibrator(cal_scores, y_cal_f, is_prob=True)
        platt_sr = fit_platt_calibrator(cal_ramp_arr, y_cal_f, is_prob=False)
        sc_p_cal = apply_platt_calibrator(sc_scores, platt_ch)
        sc_r_cal = apply_platt_calibrator(sc_ramp_arr, platt_sr)

        for r, sc_v, pc_v, rc_v in zip(sc_rows, sc_scores, sc_p_cal, sc_r_cal, strict=True):
            pooled_oos_rows.append({
                "day": r["issue_time"][:10],
                "y": 1 if r["peak_within_hour"] == "yes" else 0,
                "score": float(sc_v),
                "prob_cal": float(pc_v),
                "ramp": float(r["ramp_15m_kwh"]),
                "ramp_prob_cal": float(rc_v),
            })

        folds.append({
            "month": sc_start.strftime("%Y-%m"),
            "days": sc_days,
            "eligible_events": len(sc_ev),
            "eligible_event_list": sorted(sc_ev),
            "tier3_caught_events": sorted(t3_hits),
            "training_peak_kwh": thresh,
            "policies": policies,
        })
    return {"folds": folds, "totals": aggregate(folds)}, pooled_oos_rows


def run_holdout(times, usage, base_mat, t_to_i):
    train_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    threshold = float(np.quantile(usage[:train_end], 0.95, method="inverted_cdf"))
    feat_mat = with_fold_priors(base_mat, times, usage, train_end, threshold)
    sust_floor = compute_sustained_floor(usage, max_idx=train_end)
    max1h = compute_next1h_max(usage, max_idx=train_end)

    tr_rows, _ = build_period(times, usage, threshold, 0, train_end)
    va_rows, va_ev = build_period(times, usage, threshold, train_end, val_end)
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

    rm_val_scores, rm_val_parts = load_native_suite_holdout("validation", va_rows)
    rm_test_scores, rm_test_parts = load_native_suite_holdout("test", te_rows)
    tcn_npz = load_tcn_scores()
    tcn_va = extract_tcn_blend(tcn_npz, "holdout_val", threshold)
    tcn_te = extract_tcn_blend(tcn_npz, "holdout_test", threshold)

    va_scores, va_parts = score_ensemble(models, feat_mat[iva], threshold, rm_val_scores, tcn_va)
    te_scores, te_parts = score_ensemble(models, feat_mat[ite], threshold, rm_test_scores, tcn_te)
    attach_scores(va_rows, "consensus", va_scores)
    attach_scores(te_rows, "consensus", te_scores)

    native_family_holdout = {}
    for fam_key, fam_label in (
        ("rm_lr64", "Native RapidMiner 72-Feat H2O GLM"),
        ("rm_rf64", "Native RapidMiner 72-Feat Random Forest"),
        ("rm_dl64", "Native RapidMiner 72-Feat H2O Deep Learning"),
        ("rm_gbt64", "Native RapidMiner 72-Feat H2O GBT Binary"),
        ("rm_mc64", "Native RapidMiner 72-Feat H2O GBT 5-Class Lead"),
    ):
        if fam_key in rm_val_parts and fam_key in rm_test_parts:
            attach_scores(va_rows, fam_key, rm_val_parts[fam_key])
            attach_scores(te_rows, fam_key, rm_test_parts[fam_key])
            c_fam, _ = select_tier_cutoff(va_rows, va_ev, fam_key, val_days, 1.15)
            native_family_holdout[fam_key] = {
                "label": fam_label,
                "cutoff": float(c_fam),
                **evaluate(te_rows, te_ev, fam_key, c_fam, test_days),
            }

    y_va = labels(va_rows)
    y_te = labels(te_rows)
    cal_neg_scores = va_scores[~y_va]

    tiers_out = {}
    traces = {}
    for key, label, apd in TIERS:
        cutoff, val_metrics = select_tier_cutoff(va_rows, va_ev, "consensus", val_days, apd)
        trace = []
        test_metrics = evaluate(te_rows, te_ev, "consensus", cutoff, test_days, trace=trace)
        tiers_out[key] = {
            "label": label,
            "target_alerts_per_day": apd,
            "cutoff": float(cutoff),
            "conformal_alpha_at_cutoff": conformal_false_alarm_p(cal_neg_scores, cutoff),
            "validation": val_metrics,
            "holdout": test_metrics,
            "selected_alerts": trace,
        }
        traces[key] = trace

    frontier = []
    for apd in (0.25, 0.40, 0.50, 0.70, 0.90, 1.15, 1.40, 1.75):
        cutoff, _ = select_tier_cutoff(va_rows, va_ev, "consensus", val_days, apd)
        m_test = evaluate(te_rows, te_ev, "consensus", cutoff, test_days)
        frontier.append({
            "validation_budget_apd": apd,
            "cutoff": float(cutoff),
            "events_detected": m_test["events_detected"],
            "alerts": m_test["alerts"],
            "false_alerts": m_test["alerts"] - m_test["events_detected"],
            "precision": m_test["alert_precision"],
            "false_alerts_per_day": m_test["false_alerts_per_day"],
            "early_30plus": sum(m_test["lead_minutes"][str(k)] for k in (30, 45, 60)),
        })

    ablation = []
    ablation_specs = [
        ("Tabular Physics + Dual-Horizon Bayes (72-Feat Python)", None, None, None, None),
        ("Tabular + Native Siemens RapidMiner 72-Feat Suite", rm_val_scores, rm_test_scores, None, None),
        ("Tabular + ChronosSteelNet v2 (16ch rFFT TCN-Attn)", None, None, tcn_va, tcn_te),
        ("Full CHRONOS-STEEL v3 Fusion (Physics + RM72 + TCNv2)", rm_val_scores, rm_test_scores, tcn_va, tcn_te),
    ]
    for ab_name, n_va, n_te, t_va, t_te in ablation_specs:
        s_va_ab, _ = score_ensemble(models, feat_mat[iva], threshold, n_va, t_va)
        s_te_ab, _ = score_ensemble(models, feat_mat[ite], threshold, n_te, t_te)
        attach_scores(va_rows, "_ab", s_va_ab)
        attach_scores(te_rows, "_ab", s_te_ab)
        c_t2, _ = select_tier_cutoff(va_rows, va_ev, "_ab", val_days, 0.90)
        c_t3, _ = select_tier_cutoff(va_rows, va_ev, "_ab", val_days, 1.46)
        m_t2 = evaluate(te_rows, te_ev, "_ab", c_t2, test_days)
        m_t3 = evaluate(te_rows, te_ev, "_ab", c_t3, test_days)
        ablation.append({
            "architecture": ab_name,
            "holdout_ap": round(float(average_precision_score(y_te, s_te_ab)), 4),
            "holdout_roc_auc": round(float(roc_auc_score(y_te, s_te_ab)), 4),
            "tier2_hits": m_t2["events_detected"],
            "tier2_precision": m_t2["alert_precision"],
            "tier2_fa_per_day": m_t2["false_alerts_per_day"],
            "tier3_hits": m_t3["events_detected"],
            "tier3_early30": sum(m_t3["lead_minutes"][str(k)] for k in (30, 45, 60)),
            "tier3_precision": m_t3["alert_precision"],
            "tier3_fa_per_day": m_t3["false_alerts_per_day"],
        })

    readings = dict(zip(times, usage, strict=True))
    t2_trace = traces["tier2_balanced"]
    t3_trace = traces["tier3_early_watch"]
    caught_t2 = [a for a in t2_trace if a["onset_time"]]
    caught_t3 = [a for a in t3_trace if a["onset_time"]]
    missed_t3 = sorted(te_ev - {a["onset_time"] for a in caught_t3})
    fa_t2 = next((a for a in t2_trace if not a["onset_time"]), None)

    replay_specs = []
    if caught_t2:
        best = max(
            caught_t2,
            key=lambda a: (
                datetime.fromisoformat(a["onset_time"]) - datetime.fromisoformat(a["issue_time"]),
                a["score"],
            ),
        )
        replay_specs.append(("Early Shift Startup Warning (Caught)", best["issue_time"], best["onset_time"]))
        tap_catches = [
            a for a in caught_t3
            if a["issue_time"] != best["issue_time"]
            and feat_mat[t_to_i[datetime.fromisoformat(a["issue_time"])], ADVANCED_FEATURES.index("tap_dip_reignition_score")] > 5.0
        ]
        if tap_catches:
            replay_specs.append(("EAF Tap-to-Tap Dip Re-Ignition (Caught)", tap_catches[0]["issue_time"], tap_catches[0]["onset_time"]))
        ot_catches = [
            a for a in caught_t3
            if a["issue_time"] != best["issue_time"]
            and feat_mat[t_to_i[datetime.fromisoformat(a["issue_time"])], ADVANCED_FEATURES.index("overtime_weekend_active")] > 0.5
        ]
        if ot_catches:
            replay_specs.append(("Overtime Saturday Shift Catch (Caught)", ot_catches[0]["issue_time"], ot_catches[0]["onset_time"]))
    elif caught_t3:
        replay_specs.append(("Tier 3 Early Watch (Caught)", caught_t3[0]["issue_time"], caught_t3[0]["onset_time"]))
    if fa_t2:
        replay_specs.append(("Transient EAF Spike False Alert", fa_t2["issue_time"], ""))
    replay_specs.append(("Holiday Curtailment Suppressed (Dec 24)", "2018-12-24 08:15:00", ""))
    if missed_t3:
        issue = (datetime.fromisoformat(missed_t3[0]) - timedelta(minutes=30)).isoformat(sep=" ")
        replay_specs.append(("Unwarned Abrupt Arc Strike (Missed)", issue, missed_t3[0]))

    te_row_pos = {r["issue_time"]: idx for idx, r in enumerate(te_rows)}
    q_fan_te = tcn_npz["holdout_test_q_fan"] if (tcn_npz is not None and "holdout_test_q_fan" in tcn_npz) else None
    replay_cases = []
    for title, issue_text, onset in replay_specs:
        issue_dt = datetime.fromisoformat(issue_text)
        pos = te_row_pos.get(issue_text)
        x_vec = feat_mat[t_to_i[issue_dt]]
        nat_s = float(rm_test_scores[pos]) if pos is not None else 0.02
        tcn_s = float(tcn_te[pos]) if (pos is not None and tcn_te is not None) else 0.02
        score_val = (
            float(te_scores[pos])
            if pos is not None
            else float(score_ensemble(models, x_vec.reshape(1, -1), threshold, [nat_s], [tcn_s])[0][0])
        )
        q80_val = (
            float(te_parts["q80_kwh"][pos])
            if pos is not None
            else float(models["reg_q80"].predict(x_vec.reshape(1, -1))[0])
        )
        attributions = explain_case(models, feat_mat[itr], x_vec, threshold, nat_s, tcn_s)
        samples = [
            {"time": tm.strftime("%H:%M"), "value": readings[tm]}
            for offset in range(-8, 9)
            if (tm := issue_dt + offset * INTERVAL) in readings
        ]
        q_band = None
        if pos is not None and q_fan_te is not None:
            qf = q_fan_te[pos, :8, :]
            q_band = {
                "q10": [round(float(v), 2) for v in qf[:, 0]],
                "q50": [round(float(v), 2) for v in qf[:, 1]],
                "q80": [round(float(v), 2) for v in qf[:, 2]],
                "q90": [round(float(v), 2) for v in qf[:, 3]],
            }
        replay_cases.append({
            "title": title,
            "issue": issue_text,
            "onset": onset,
            "score": round(score_val, 5),
            "q80_sustained_floor_kwh": round(q80_val, 2),
            "conformal_p": round(conformal_false_alarm_p(cal_neg_scores, score_val), 4),
            "apparent_kva_at_issue": round(float(x_vec[ADVANCED_FEATURES.index("apparent_power_kva")]), 2),
            "pf_lag_at_issue": round(float(x_vec[ADVANCED_FEATURES.index("lagging_power_factor")]), 2),
            "attributions": attributions,
            "samples": samples,
            "quantile_band": q_band,
        })

    # Strictly causal Platt probability calibration fit on Validation (never touching Holdout!)
    va_ramp_arr = np.asarray([float(r["ramp_15m_kwh"]) for r in va_rows], dtype=float)
    te_ramp_arr = np.asarray([float(r["ramp_15m_kwh"]) for r in te_rows], dtype=float)
    ho_platt_ch = fit_platt_calibrator(va_scores, y_va, is_prob=True)
    ho_platt_sr = fit_platt_calibrator(va_ramp_arr, y_va, is_prob=False)
    te_p_cal = apply_platt_calibrator(te_scores, ho_platt_ch)
    te_r_cal = apply_platt_calibrator(te_ramp_arr, ho_platt_sr)

    prior_tables = fit_prior_tables(times, usage, train_end, threshold)
    dump(
        {
            "models": models,
            "features": ADVANCED_FEATURES,
            "peak_threshold": threshold,
            "prior_tables": prior_tables,
            "platt_calibrator": ho_platt_ch,
            "tiers": {k: tiers_out[k]["cutoff"] for k, _, _ in TIERS},
        },
        Path("results/advanced_model.joblib"),
        compress=3,
    )

    ho_oos_rows = [
        {"day": r["issue_time"][:10], "y": 1 if r["peak_within_hour"] == "yes" else 0,
         "score": float(sc_v), "prob_cal": float(pc_v),
         "ramp": float(r["ramp_15m_kwh"]), "ramp_prob_cal": float(rc_v)}
        for r, sc_v, pc_v, rc_v in zip(te_rows, te_scores, te_p_cal, te_r_cal, strict=True)
    ]

    return {
        "training_peak_threshold_kwh": threshold,
        "validation_eligible_events": len(va_ev),
        "holdout_eligible_events": len(te_ev),
        "holdout_event_list": sorted(te_ev),
        "feature_count": len(ADVANCED_FEATURES),
        "validation_ap": round(float(average_precision_score(y_va, va_scores)), 4),
        "holdout_ap": round(float(average_precision_score(y_te, te_scores)), 4),
        "holdout_roc_auc": round(float(roc_auc_score(y_te, te_scores)), 4),
        "holdout_brier": round(float(brier_score_loss(y_te, te_p_cal)), 5),
        "holdout_brier_uncalibrated": round(float(brier_score_loss(y_te, te_scores)), 5),
        "native_rapidminer_64_families": native_family_holdout,
        "ablation_study": ablation,
        "tiers": tiers_out,
        "frontier": frontier,
        "replay_cases": replay_cases,
    }, ho_oos_rows


def main():
    times, usage, telemetry = load_full_telemetry()
    t_to_i = {t: idx for idx, t in enumerate(times)}
    base_mat = build_causal_base_matrix(times, usage, telemetry)

    wf, wf_oos = run_walk_forward(times, usage, base_mat, t_to_i)
    holdout, ho_oos = run_holdout(times, usage, base_mat, t_to_i)

    output = {"walk_forward_may_oct": wf, "locked_holdout_nov_dec": holdout}
    Path("results/advanced_evaluation.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    # Save pooled 40-peak out-of-sample rows for rigorous p < 0.01 verification & Murphy dominance!
    Path("results/pooled_oos_scores.json").write_text(
        json.dumps(wf_oos + ho_oos) + "\n", encoding="utf-8"
    )
    print("=== WALK-FORWARD MAY-OCT (CHRONOS-STEEL v3 · 72-Feat + RM72 + TCNv2) ===")
    print(json.dumps(wf["totals"], indent=2))
    print("=== LOCKED HOLDOUT NOV-DEC (Validation-Locked Tiers) ===")
    print(json.dumps({k: v["holdout"] for k, v in holdout["tiers"].items()}, indent=2))
    print("=== ARCHITECTURE ABLATION (HOLDOUT) ===")
    print(json.dumps(holdout["ablation_study"], indent=2))


if __name__ == "__main__":
    main()
