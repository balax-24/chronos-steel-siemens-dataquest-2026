"""CHRONOS-STEEL v6, step 1: clean out-of-sample scores for every chronological fold.

Differences from v5 (see AUDIT_V6.md):
  * the two rule features derived from inspecting missed Nov-Dec peaks are removed;
  * the hand-set score boosts and regime gates are removed;
  * no fusion weight is fitted here, so no fold can borrow a weight from its own future.

Folds are independent and run in parallel. Output: results/v6_oos_scores.npz
"""

import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "3")
warnings.filterwarnings("ignore")

import numpy as np

from advanced_pipeline import (
    compute_next1h_max, compute_sustained_floor, extract_tcn_blend, fit_ensemble,
    load_native_wf64, load_tcn_scores, row_indices, score_ensemble,
)
from hmm_metallurgy import build_80_feature_matrix
from peak_warning import TRAIN_END, VALIDATION_END, build_period
from penta_paradigm_v5 import align_by_timestamp, fit_hmm_boosters
from physics_engine import PHYSICS_FEATURES, build_causal_base_matrix, load_full_telemetry, with_fold_priors
from quad_paradigm_v4 import extract_patch_blend, load_patch_preds, load_rm_v4_enhanced
from train_peak_warning import labels
from walk_forward import MONTHS, lead_labels

EXPERTS = ("physics", "hmm_gbdt", "rapidminer", "tcn", "patch", "ssm")
FOLDS = tuple(f"m{m:02d}" for m in MONTHS) + ("holdout",)
ALT_QUANTILES = (0.90, 0.925, 0.975)
OUT = "results/v6_oos_scores.npz"
_S = {}


def fold_bounds(times, fold):
    """(train_stop, score_start, score_stop) as row indices."""
    if fold == "holdout":
        return times.index(TRAIN_END), times.index(VALIDATION_END), len(times)
    m = int(fold[1:])
    return tuple(times.index(datetime(2018, k, 1)) for k in (m - 1, m, m + 1))


def ungated_physics(models, X, th):
    score, parts = score_ensemble(models, X, th)
    return score / parts["active_gate"]


def hmm_gbdt_score(b, X):
    p = {k: np.clip(b[k].predict_proba(X)[:, 1], 1e-4, 0.999) for k in ("hgbt", "xgb", "lgb", "et")}
    unweight = lambda q, c: q / (q + c * (1.0 - q))  # undo the class weighting used in training
    return 0.22 * unweight(p["hgbt"], 12) + 0.25 * unweight(p["xgb"], 3) + 0.18 * unweight(p["lgb"], 3) + 0.35 * p["et"]


def _init(base):
    _S["base"] = base
    _S["t"], _S["u"], _S["tel"] = load_full_telemetry()


def run_task(task):
    fold, quantile = task
    times, usage, tel = _S["t"], _S["u"], _S["tel"]
    a, b, c = fold_bounds(times, fold)
    th = float(np.quantile(usage[:a], quantile, method="inverted_cdf"))
    X = with_fold_priors(_S["base"], times, usage, a, th)
    t2i = {t: i for i, t in enumerate(times)}
    train, _ = build_period(times, usage, th, 0, a)
    it = row_indices(train, t2i)
    models = fit_ensemble(X[it], labels(train), lead_labels(train), compute_sustained_floor(usage, a)[it],
                          compute_next1h_max(usage, a)[it], th)
    main = quantile == 0.95
    if main:
        hmm, _ = build_80_feature_matrix(times, usage, tel, a)
        X78 = np.hstack([X, hmm[:, :6]])  # HMM state posteriors + entropy only
        boosters = fit_hmm_boosters(X78[it], labels(train))
        tcn, pat, ssm = load_tcn_scores(), load_patch_preds(), np.load("results/ssm_v5_predictions.npz")
    out = {}
    for part, lo, hi in (("cal", a, b), ("score", b, c)):
        rows, _ = build_period(times, usage, th, lo, hi)
        i = row_indices(rows, t2i)
        lead = np.array([0 if not r["onset_time"] else t2i[datetime.fromisoformat(r["onset_time"])] - k
                         for r, k in zip(rows, i, strict=True)])
        columns = [ungated_physics(models, X[i], th)]
        if main:
            if fold == "holdout":
                rm = load_rm_v4_enhanced({"cal": "validation", "score": "test"}[part], rows)[0]
                key = {"cal": "holdout_val", "score": "holdout_test"}[part]
            else:
                rm, key = load_native_wf64(int(fold[1:]), part, rows), f"{fold}_{part}"
            patch = align_by_timestamp(extract_patch_blend(pat, key, th), rows, times, usage, a, lo, hi)
            columns += [hmm_gbdt_score(boosters, X78[i]), rm, extract_tcn_blend(tcn, key, th), patch,
                        extract_patch_blend(ssm, key, th)]
        tag = f"{fold}_{part}" if main else f"q{quantile:g}_{fold}_{part}"
        out |= {f"{tag}_idx": i, f"{tag}_lead": lead, f"{tag}_scores": np.column_stack(columns),
                f"{tag}_ramp": X[i, PHYSICS_FEATURES.index("ramp_15m_kwh")],
                f"{tag}_days": np.array((times[hi - 1] - times[lo]).days + 1)}
    print(f"  {fold} q={quantile:g} done", flush=True)
    return out


def main():
    times, usage, tel = load_full_telemetry()
    base = build_causal_base_matrix(times, usage, tel)
    tasks = [(f, 0.95) for f in FOLDS] + [(f, q) for q in ALT_QUANTILES for f in FOLDS]
    merged = {}
    with ProcessPoolExecutor(4, initializer=_init, initargs=(base,)) as pool:
        for part in pool.map(run_task, tasks):
            merged |= part
    np.savez_compressed(OUT, **merged)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
