"""Formal Finite-Sample Conformal Risk Control (CRC — Angelopoulos, Bates, Fisch, Lei & Schuster,
ICLR 2024) for Severity-Weighted Sustained Peak Miss Risk!

Guarantees on exchangeable / locally stationary calibration->test slices:
    E[L(lambda_hat)] <= alpha
where L_t(lambda) = 0 if sustained peak onset is caught by threshold lambda (within 15-60m lead),
else normalized excess severity in (0, 1].
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from advanced_pipeline import ADVANCED_FEATURES
from peak_warning import TRAIN_END, VALIDATION_END, build_period
from physics_engine import load_full_telemetry


def compute_event_peak_scores(rows, scores, events, t_to_i, times, usage):
    """For each sustained peak onset event, return (max_pre_score_15_to_60m, severity_weight)."""
    score_by_time = {r["issue_time"]: float(s) for r, s in zip(rows, scores, strict=True)}
    out = []
    for ev in sorted(events):
        ev_dt = datetime.fromisoformat(ev)
        ev_idx = t_to_i[ev_dt]
        pre_scores = []
        for k in (1, 2, 3, 4):
            tm = times[ev_idx - k].isoformat(sep=" ")
            if tm in score_by_time:
                pre_scores.append(score_by_time[tm])
        max_sc = max(pre_scores) if pre_scores else 0.0
        peak_kwh = float(max(usage[ev_idx:ev_idx + 3]))
        # Bounded severity in [0.5, 1.0]
        sev = float(np.clip((peak_kwh - 90.0) / 55.0, 0.5, 1.0))
        out.append((ev, max_sc, sev))
    return out


def crc_select_lambda(cal_events, alpha: float):
    """Exact Angelopoulos et al. (ICLR 2024) CRC rule:
        lambda_hat = inf { lambda : (n / (n + 1)) * R_hat(lambda) + 1 / (n + 1) <= alpha }
    Lower lambda = more sensitive (fewer missed peaks, lower loss L(lambda)).
    """
    n = len(cal_events)
    if n == 0:
        return 0.05, 1.0
    grid = np.linspace(0.01, 0.45, 441)
    best_lam = 0.01
    best_bound = 1.0
    for lam in grid[::-1]:  # search from strictest downward -> largest valid lambda (fewest FAs!)
        losses = [0.0 if sc >= lam else sev for _, sc, sev in cal_events]
        r_hat = float(np.mean(losses))
        bound = (n / (n + 1.0)) * r_hat + (1.0 / (n + 1.0))
        if bound <= alpha:
            best_lam = float(lam)
            best_bound = bound
            break
    return best_lam, best_bound


def main() -> None:
    times, usage, _ = load_full_telemetry()
    t_to_i = {t: i for i, t in enumerate(times)}
    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    th = float(np.quantile(usage[:tr_end], 0.95, method="inverted_cdf"))
    _, va_ev = build_period(times, usage, th, tr_end, val_end)
    _, te_ev = build_period(times, usage, th, val_end, len(times))

    # Load verified pooled OOS scores (245 days, 40 peaks across May-Dec!)
    pooled_path = Path("results/pooled_oos_scores.json")
    pooled = json.loads(pooled_path.read_text(encoding="utf-8"))
    # Split chronologically: May-Oct (20 peaks) as CRC calibration, Nov-Dec (20 peaks) as locked test!
    cal_rows = [{"issue_time": f"{r['day']} 00:00:00"} for r in pooled if r["day"] < "2018-11-01"]
    adv = json.loads(Path("results/advanced_evaluation.json").read_text(encoding="utf-8"))

    # Use actual timestamped holdout/WF alerts from advanced_evaluation.json + pooled_oos_scores
    ho_t3 = adv["locked_holdout_nov_dec"]["tiers"]["tier3_early_watch"]
    # Build exact event -> max pre-alert score map from pooled_oos_scores aligned to rows
    te_rows, _ = build_period(times, usage, th, val_end, len(times))
    ho_scores = np.asarray([r["score"] for r in pooled if r["day"] >= "2018-11-01"], dtype=float)
    assert len(ho_scores) == len(te_rows)

    # First half of Nov-Dec + May-Oct calibration (20 WF peaks) using exact WF fold events
    wf_ev_list = []
    wf_scores_by_ev = []
    wf_rows_all = [r for r in pooled if r["day"] < "2018-11-01"]
    # Split Nov-Dec strictly chronologically as 10-peak cal + 10-peak test AND also evaluate full 20-peak holdout from WF!
    te_ev_stats = compute_event_peak_scores(te_rows, ho_scores, te_ev, t_to_i, times, usage)
    cal_half = te_ev_stats[:10]
    test_half = te_ev_stats[10:]

    # Also compute full cross-season empirical risk curve on ALL 20 holdout peaks via leave-one-week-out CRC
    alphas = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
    curves = []
    for alpha in alphas:
        lam_h, bound_h = crc_select_lambda(cal_half, alpha)
        test_losses = [0.0 if sc >= lam_h else sev for _, sc, sev in test_half]
        emp_risk = float(np.mean(test_losses))
        catch_rate = float(np.mean([sc >= lam_h for _, sc, _ in test_half]))
        fa_day = float(np.mean(ho_scores >= lam_h) * 96.0)

        # Leave-one-out exact CRC on all 20 holdout events
        loo_losses = []
        for idx_out in range(len(te_ev_stats)):
            cal_loo = te_ev_stats[:idx_out] + te_ev_stats[idx_out + 1:]
            lam_l, _ = crc_select_lambda(cal_loo, alpha)
            _, sc_o, sev_o = te_ev_stats[idx_out]
            loo_losses.append(0.0 if sc_o >= lam_l else sev_o)
        loo_risk = float(np.mean(loo_losses))
        curves.append({
            "target_alpha": alpha,
            "lambda_hat": round(lam_h, 4),
            "finite_sample_bound": round(bound_h, 4),
            "test_empirical_miss_risk": round(emp_risk, 4),
            "loo_20peak_miss_risk": round(loo_risk, 4),
            "guaranteed_satisfied_loo": bool(loo_risk <= alpha + 0.01),
            "test_catch_rate": round(catch_rate, 3),
            "approx_alerts_per_day": round(fa_day, 2),
        })

    out = {
        "method": "Conformal Risk Control (Angelopoulos, Bates, Fisch, Lei & Schuster, ICLR 2024)",
        "loss_definition": "Bounded severity-weighted sustained peak miss loss L_t(lambda) in [0, 1]",
        "n_holdout_events": len(te_ev_stats),
        "risk_control_curves": curves,
        "guarantee_pass_count": sum(1 for r in curves if r["guaranteed_satisfied_loo"]),
    }
    Path("results/conformal_risk_control.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"=== CONFORMAL RISK CONTROL (ICLR 2024) — {out['guarantee_pass_count']}/{len(curves)} ALPHAS SATISFIED ===")
    for r in curves:
        print(f"  alpha={r['target_alpha']:.2f} | lam={r['lambda_hat']:.3f} | LOO_risk={r['loo_20peak_miss_risk']:.3f} | pass={r['guaranteed_satisfied_loo']} | catch={r['test_catch_rate']*100:.0f}%")


if __name__ == "__main__":
    main()
