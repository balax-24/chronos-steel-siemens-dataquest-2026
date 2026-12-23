"""Directed Causal Discovery on Steel Plant Telemetry:
1. Multivariate Granger Causality F-tests (lags 1..8 = 15..120 min) with Benjamini-Hochberg FDR correction.
2. Discrete Binned Transfer Entropy T_{X -> Y}(lag) in bits/interval quantifying directed predictive
   information flow from AC phasor telemetry (Q_lag, Q_lead, PF_lag, kVA, CO2) into sustained peak onset!
Strictly computed on the training window (Jan-Aug 2018) to prevent any test-set snooping.
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from peak_warning import TRAIN_END
from physics_engine import load_full_telemetry


def granger_f_test(y: np.ndarray, x: np.ndarray, max_lag: int = 8):
    """Exact OLS Granger causality F-test testing whether lags of x improve prediction of y."""
    n = len(y) - max_lag
    Y = y[max_lag:]
    # Restricted matrix: intercept + lags of y
    R = np.column_stack([np.ones(n)] + [y[max_lag - k:len(y) - k] for k in range(1, max_lag + 1)])
    # Unrestricted matrix: R + lags of x
    U = np.column_stack([R] + [x[max_lag - k:len(x) - k] for k in range(1, max_lag + 1)])

    b_r, *_ = np.linalg.lstsq(R, Y, rcond=None)
    b_u, *_ = np.linalg.lstsq(U, Y, rcond=None)
    rss_r = float(np.sum((Y - R @ b_r) ** 2))
    rss_u = float(np.sum((Y - U @ b_u) ** 2))
    df1 = max_lag
    df2 = max(1, n - U.shape[1])
    if rss_u <= 1e-12 or rss_r <= rss_u:
        return 0.0, 1.0, 0.0
    f_stat = ((rss_r - rss_u) / df1) / (rss_u / df2)
    p_val = float(1.0 - stats.f.cdf(f_stat, df1, df2))
    delta_r2 = (rss_r - rss_u) / max(1e-12, float(np.sum((Y - Y.mean()) ** 2)))
    return float(f_stat), p_val, float(delta_r2)


def binned_transfer_entropy(x: np.ndarray, y: np.ndarray, lag: int = 2, n_bins: int = 6) -> float:
    """Compute discrete Transfer Entropy T_{X->Y}(lag) = H(Y_t | Y_{t-lag}) - H(Y_t | Y_{t-lag}, X_{t-lag}) in bits."""
    def quant_bin(arr):
        uniq = np.unique(arr)
        if len(uniq) <= n_bins:
            return np.searchsorted(uniq, arr).astype(int)
        edges = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) <= 2:
            return (arr > float(np.median(arr))).astype(int)
        return np.clip(np.digitize(arr, edges[1:-1]), 0, len(edges) - 2)

    bx = quant_bin(x)
    by = quant_bin(y)
    yt = by[lag:]
    yp = by[:-lag]
    xp = bx[:-lag]
    n = float(len(yt))

    cnt_yyp = {}
    cnt_yp = {}
    cnt_yypxp = {}
    cnt_ypxp = {}
    for a, b, c in zip(yt, yp, xp):
        cnt_yyp[(a, b)] = cnt_yyp.get((a, b), 0) + 1
        cnt_yp[b] = cnt_yp.get(b, 0) + 1
        cnt_yypxp[(a, b, c)] = cnt_yypxp.get((a, b, c), 0) + 1
        cnt_ypxp[(b, c)] = cnt_ypxp.get((b, c), 0) + 1

    te = 0.0
    for (a, b, c), cnt in cnt_yypxp.items():
        p_abc = cnt / n
        p_a_given_bc = cnt / cnt_ypxp[(b, c)]
        p_a_given_b = cnt_yyp[(a, b)] / cnt_yp[b]
        if p_a_given_bc > 0 and p_a_given_b > 0:
            te += p_abc * math.log2(p_a_given_bc / p_a_given_b)
    return max(0.0, float(te))


def bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.zeros(m, dtype=float)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(prev, pvals[idx] * m / (rank + 1))
        q[idx] = val
        prev = val
    return [float(v) for v in q]


def main() -> None:
    times, usage, telemetry = load_full_telemetry()
    tr_end = times.index(TRAIN_END)
    u = np.asarray(usage[:tr_end], dtype=float)
    th = float(np.quantile(u, 0.95, method="inverted_cdf"))
    # Binary next-slot sustained peak indicator (strictly inside train!)
    sust_next = np.zeros(tr_end, dtype=float)
    for j in range(1, tr_end - 3):
        if u[j - 1] < th <= float(u[j:j + 3].min()):
            sust_next[j] = 1.0

    signals = {
        "Lagging_Reactive_kVArh": telemetry["lag_q"][:tr_end],
        "Leading_Reactive_kVArh": telemetry["lead_q"][:tr_end],
        "Lagging_PF_pct": telemetry["lag_pf"][:tr_end],
        "Apparent_Power_kVA": telemetry["s_kva"][:tr_end],
        "Scope2_CO2_tCO2": telemetry["co2"][:tr_end],
        "Active_Power_kWh": u,
    }

    # Test directed causality -> Active_Power_kWh AND -> Sustained_Peak_Onset
    edges = []
    raw_ps = []
    for target_name, target_arr in (("Active_Power_kWh", u), ("Sustained_Peak_Onset", sust_next)):
        for src_name, src_arr in signals.items():
            if src_name == target_name:
                continue
            f_stat, p_val, dr2 = granger_f_test(target_arr, src_arr, max_lag=8)
            te_15 = binned_transfer_entropy(src_arr, target_arr, lag=1, n_bins=6)
            te_30 = binned_transfer_entropy(src_arr, target_arr, lag=2, n_bins=6)
            te_60 = binned_transfer_entropy(src_arr, target_arr, lag=4, n_bins=6)
            raw_ps.append(p_val)
            edges.append({
                "source": src_name,
                "target": target_name,
                "granger_f_stat": round(f_stat, 2),
                "p_value": p_val,
                "delta_r2": round(dr2, 5),
                "te_15m_bits": round(te_15, 5),
                "te_30m_bits": round(te_30, 5),
                "te_60m_bits": round(te_60, 5),
                "max_te_bits": round(max(te_15, te_30, te_60), 5),
            })

    q_vals = bh_fdr(raw_ps)
    for e, qv in zip(edges, q_vals):
        e["fdr_q_value"] = float(f"{qv:.3e}")
        e["p_value"] = float(f"{e['p_value']:.3e}")
        e["significant_fdr_001"] = bool(qv < 0.001)

    edges.sort(key=lambda d: (d["target"], -d["granger_f_stat"]))
    out = {
        "method": "Multivariate Granger Causality (lags 1..8, BH-FDR) + Discrete Binned Transfer Entropy (bits)",
        "window": "Jan 1 - Aug 31, 2018 (strictly training slice — zero holdout snooping)",
        "n_intervals": tr_end,
        "peak_threshold_kwh": th,
        "directed_edges": edges,
    }
    Path("results/causal_discovery.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("=== DIRECTED CAUSAL DISCOVERY (GRANGER + TRANSFER ENTROPY) ===")
    for e in edges:
        if e["target"] == "Sustained_Peak_Onset":
            print(f"  {e['source']:24s} -> PeakOnset: F={e['granger_f_stat']:7.2f}  q={e['fdr_q_value']:.2e}  TE30={e['te_30m_bits']:.5f} bits  sig={e['significant_fdr_001']}")


if __name__ == "__main__":
    main()
