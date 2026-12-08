"""ChronosSteelNet v2: Multi-Scale Dilated Causal TCN + rFFT Spectral Furnace-Cycle Block
+ 4-Head Masked Self-Attention with Multi-Day Aligned Historical Context (t-24h, t-48h, t-7d),
Non-Crossing 16-Horizon Active Quantile Tube, Reactive Co-Forecasting, Discrete-Time Survival
Hazard, and Hard-Negative Transient-Spike Discriminator."""

import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from peak_warning import INPUT, INTERVAL, TRAIN_END, VALIDATION_END, build_period

SEQ_LEN = 96          # 24 hours at 15-minute cadence
HORIZONS = 16         # 4 hours (+15 min .. +240 min)
QUANTILES = (0.10, 0.50, 0.80, 0.90, 0.95)
LEAD_WEIGHTS = (0.78, 1.0, 1.0, 1.0)
MONTHS = range(5, 11)
SEEDS = (42, 108)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_channels(path: Path = INPUT):
    """Build strictly causal 16-channel sequence tensor with multi-day aligned memory & overtime flags."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = sorted(
            csv.DictReader(source),
            key=lambda r: datetime.strptime(r["date"], "%d/%m/%Y %H:%M"),
        )
    times = tuple(datetime.strptime(r["date"], "%d/%m/%Y %H:%M") for r in rows)
    usage = tuple(float(r["Usage_kWh"]) for r in rows)
    if any(b - a != INTERVAL for a, b in zip(times, times[1:])):
        raise ValueError("Expected continuous 15-minute timeline.")

    n = len(rows)
    u = np.asarray(usage, dtype=np.float32)
    lag_q = np.asarray([float(r["Lagging_Current_Reactive.Power_kVarh"]) for r in rows], dtype=np.float32)
    lead_q = np.asarray([float(r["Leading_Current_Reactive_Power_kVarh"]) for r in rows], dtype=np.float32)
    lag_pf = np.asarray([float(r["Lagging_Current_Power_Factor"]) for r in rows], dtype=np.float32)
    co2 = np.asarray([float(r["CO2(tCO2)"]) * 1000.0 for r in rows], dtype=np.float32)
    app_s = 4.0 * np.hypot(u, lag_q - lead_q)

    dp = np.zeros_like(u)
    dp[1:] = u[1:] - u[:-1]

    tap_dip = np.zeros_like(u)
    for i in range(4, n):
        rmax = max(float(u[i - 3]), float(u[i - 2]), float(u[i - 1]))
        if u[i] >= 55.0 and rmax >= 90.0:
            tap_dip[i] = max(0.0, rmax - float(u[i]))

    # Strictly causal aligned historical lookbacks:
    # 1. Yesterday upcoming-1h sustained floor (max idx i-90 <= i!)
    # 2. 48-hour ago same slot (i-192)
    # 3. 7-day ago upcoming-1h sustained floor (max idx i-666 <= i!)
    u_yest = np.zeros_like(u)
    u_yest_floor = np.zeros_like(u)
    u_48h = np.zeros_like(u)
    u_week_floor = np.zeros_like(u)
    ot_wknd = np.zeros_like(u)
    wknd = np.asarray([1.0 if t.weekday() >= 5 else 0.0 for t in times], dtype=np.float32)

    for i in range(96, n):
        u_yest[i] = u[i - 96]
        u_yest_floor[i] = max(float(u[i - 96 + k:i - 96 + k + 3].min()) for k in range(1, 5))
        u_48h[i] = u[i - 192] if i >= 192 else u[i - 96]
        if i >= 672:
            u_week_floor[i] = max(float(u[i - 672 + k:i - 672 + k + 3].min()) for k in range(1, 5))
        else:
            u_week_floor[i] = u_yest_floor[i]
        if wknd[i] > 0.5 and (u[i] >= 30.0 or float(u[i - 15:i + 1].max()) >= 55.0):
            ot_wknd[i] = 1.0

    slots = np.asarray([(t.hour * 4 + t.minute // 15) for t in times], dtype=np.float32)
    phase = 2.0 * math.pi * slots / 96.0
    eff_wknd = np.maximum(0.0, wknd - ot_wknd)

    channels = np.stack(
        [
            u, lag_q, lead_q, lag_pf, app_s, co2, dp, tap_dip,
            u_yest, u_yest_floor, u_48h, u_week_floor,
            np.sin(phase), np.cos(phase), eff_wknd, ot_wknd,
        ],
        axis=1,
    )
    return times, usage, lag_q, channels


class CausalBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float = 0.14):
        super().__init__()
        self.pad = (3 - 1) * dilation
        self.conv1 = nn.Conv1d(width, width, kernel_size=3, dilation=dilation)
        self.norm1 = nn.GroupNorm(4, width)
        self.conv2 = nn.Conv1d(width, width, kernel_size=3, dilation=dilation)
        self.norm2 = nn.GroupNorm(4, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.drop(F.gelu(self.norm1(self.conv1(h))))
        h = F.pad(h, (self.pad, 0))
        h = self.drop(F.gelu(self.norm2(self.conv2(h))))
        return x + h


class ChronosSteelNet(nn.Module):
    """v2: Dilated Causal TCN + 4-Head Causal Self-Attention + Causal rFFT Spectral Tap-Cycle Encoder."""

    def __init__(self, in_channels: int = 16, width: int = 80):
        super().__init__()
        self.stem = nn.Conv1d(in_channels, width, kernel_size=1)
        self.blocks = nn.Sequential(
            CausalBlock(width, 1, dropout=0.14),
            CausalBlock(width, 2, dropout=0.14),
            CausalBlock(width, 4, dropout=0.14),
            CausalBlock(width, 8, dropout=0.14),
        )
        self.attn_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(embed_dim=width, num_heads=4, dropout=0.12, batch_first=True)

        # Causal 4-hour (16-step) rFFT spectral encoder over Active kWh & Reactive kVArh (9 freq bins x 2 ch = 18)
        self.spec_mlp = nn.Sequential(
            nn.Linear(18, 32),
            nn.GELU(),
            nn.LayerNorm(32),
        )
        self.post_norm = nn.LayerNorm(width * 2 + 32)

        feat_dim = width * 2 + 32
        self.head_q_raw = nn.Linear(feat_dim, HORIZONS * len(QUANTILES))
        self.head_q_reac = nn.Linear(feat_dim, HORIZONS)
        self.head_hazard = nn.Linear(feat_dim, 4)
        self.head_sust = nn.Linear(feat_dim, 1)

    def forward(self, x: torch.Tensor):
        # x: (B, L=96, C=16)
        h_seq = self.blocks(F.gelu(self.stem(x.transpose(1, 2)))).transpose(1, 2)
        L = h_seq.size(1)
        causal_mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        h_norm = self.attn_norm(h_seq)
        attn_out, _ = self.attn(h_norm, h_norm, h_norm, attn_mask=causal_mask, need_weights=False)

        # Causal 4-hour rFFT log-magnitude spectrum on channels 0 (Active kWh) & 1 (Reactive kVArh)
        recent_16 = x[:, -16:, :2]
        spec = torch.log1p(torch.abs(torch.fft.rfft(recent_16, dim=1))).reshape(x.size(0), -1)
        spec_emb = self.spec_mlp(spec)

        feat = self.post_norm(torch.cat([h_seq[:, -1, :], attn_out[:, -1, :], spec_emb], dim=-1))

        raw = self.head_q_raw(feat).view(-1, HORIZONS, len(QUANTILES))
        q50 = raw[:, :, 1]
        q10 = q50 - F.softplus(raw[:, :, 0])
        q80 = q50 + F.softplus(raw[:, :, 2])
        q90 = q80 + F.softplus(raw[:, :, 3])
        q95 = q90 + F.softplus(raw[:, :, 4])
        q_tube = torch.stack([q10, q50, q80, q90, q95], dim=-1)

        q_reac = F.softplus(self.head_q_reac(feat))
        hazards = torch.sigmoid(self.head_hazard(feat))
        sust_logit = self.head_sust(feat).squeeze(-1)
        return q_tube, q_reac, hazards, sust_logit


def survival_probs(hazards: torch.Tensor) -> torch.Tensor:
    surv = torch.ones_like(hazards[:, :1])
    probs = []
    for k in range(4):
        hk = hazards[:, k:k + 1]
        probs.append(surv * hk)
        surv = surv * (1.0 - hk)
    probs.append(surv)
    return torch.cat(probs, dim=1)


def make_windows(channels, usage, lag_q, rows, t_to_i, threshold, max_valid_idx=None):
    u = np.asarray(usage, dtype=np.float32)
    q = np.asarray(lag_q, dtype=np.float32)
    n_tot = len(u) if max_valid_idx is None else max_valid_idx
    indices = [t_to_i[datetime.fromisoformat(r["issue_time"])] for r in rows]

    X = np.stack([channels[i - SEQ_LEN + 1:i + 1] for i in indices], axis=0)
    y_future = np.zeros((len(indices), HORIZONS), dtype=np.float32)
    y_reac = np.zeros((len(indices), HORIZONS), dtype=np.float32)
    valid_h = np.zeros((len(indices), HORIZONS), dtype=np.float32)

    for r_i, idx in enumerate(indices):
        end_i = min(n_tot, idx + 1 + HORIZONS)
        span = max(0, end_i - (idx + 1))
        if span > 0:
            y_future[r_i, :span] = u[idx + 1:idx + 1 + span]
            y_reac[r_i, :span] = q[idx + 1:idx + 1 + span]
            valid_h[r_i, :span] = 1.0
        if span < HORIZONS:
            fill_u = u[end_i - 1] if span > 0 else u[idx]
            fill_q = q[end_i - 1] if span > 0 else q[idx]
            y_future[r_i, span:] = fill_u
            y_reac[r_i, span:] = fill_q

    y_bin = np.asarray([1.0 if r["peak_within_hour"] == "yes" else 0.0 for r in rows], dtype=np.float32)
    lead_map = {15: 0, 30: 1, 45: 2, 60: 3}
    y_surv = np.asarray([
        lead_map[int((datetime.fromisoformat(r["onset_time"]) - datetime.fromisoformat(r["issue_time"])).total_seconds() / 60)]
        if r["onset_time"] else 4
        for r in rows
    ], dtype=np.int64)

    sample_w = np.asarray([
        3.8 if (not r["onset_time"] and float(u[i + 1:min(n_tot, i + 5)].max()) >= threshold) else 1.0
        for r, i in zip(rows, indices, strict=True)
    ], dtype=np.float32)
    return X, y_future, y_reac, valid_h, y_bin, y_surv, sample_w


def _train_single_seed(seed, X_tr_n, yf_tr, yr_tr, vh_tr, yb_tr, ys_tr, sw_tr, X_evals_n, epochs, batch_size, device):
    set_seed(seed)
    model = ChronosSteelNet(in_channels=X_tr_n.shape[-1], width=80).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)
    pos_weight = torch.tensor([min(32.0, (len(yb_tr) - yb_tr.sum()) / max(1.0, yb_tr.sum()))], device=device)

    ds = TensorDataset(
        torch.from_numpy(X_tr_n),
        torch.from_numpy(yf_tr / 100.0),
        torch.from_numpy(yr_tr / 50.0),
        torch.from_numpy(vh_tr),
        torch.from_numpy(yb_tr),
        torch.from_numpy(ys_tr),
        torch.from_numpy(sw_tr),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, byf, byr, bvh, byb, bys, bsw in loader:
            bx, byf, byr, bvh = bx.to(device), byf.to(device), byr.to(device), bvh.to(device)
            byb, bys, bsw = byb.to(device), bys.to(device), bsw.to(device)
            opt.zero_grad()
            q_tube, q_reac, hazards, sust_logit = model(bx)
            l_q = 0.0
            for q_idx, qv in enumerate(QUANTILES):
                err = (byf - q_tube[:, :, q_idx]) * bvh
                l_q = l_q + torch.maximum(qv * err, (qv - 1.0) * err).sum() / bvh.sum().clamp(min=1.0)
            l_q = l_q / len(QUANTILES)

            l_reac = (F.smooth_l1_loss(q_reac, byr, reduction="none") * bvh).sum() / bvh.sum().clamp(min=1.0)
            sp = torch.clamp(survival_probs(hazards), 1e-6, 1.0)
            cls_w = torch.where(bys < 4, 8.5, 1.0)
            l_surv = (-torch.log(sp[torch.arange(len(bys), device=device), bys]) * cls_w).mean()
            l_bin = (
                F.binary_cross_entropy_with_logits(sust_logit, byb, pos_weight=pos_weight, reduction="none") * bsw
            ).mean()
            loss = l_q + 0.35 * l_reac + 0.85 * l_surv + 0.85 * l_bin
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    wt = np.asarray(LEAD_WEIGHTS, dtype=np.float32)
    outs = []
    with torch.no_grad():
        for X_n in X_evals_n:
            preds_q, preds_r, preds_sp, preds_sust = [], [], [], []
            for start in range(0, len(X_n), 1024):
                bx = torch.from_numpy(X_n[start:start + 1024]).to(device)
                qt, qr, hz, sl = model(bx)
                preds_q.append((qt.cpu().numpy() * 100.0).clip(min=0.0))
                preds_r.append((qr.cpu().numpy() * 50.0).clip(min=0.0))
                preds_sp.append(survival_probs(hz).cpu().numpy())
                preds_sust.append(torch.sigmoid(sl).cpu().numpy())
            q_kwh = np.concatenate(preds_q, axis=0)
            r_kvarh = np.concatenate(preds_r, axis=0)
            sp_arr = np.concatenate(preds_sp, axis=0)
            sust_p = np.concatenate(preds_sust, axis=0)
            surv_sc = sp_arr[:, :4] @ wt
            early30_prob = sp_arr[:, 1:4].sum(axis=1)
            q80_next6 = q_kwh[:, :6, 2]
            sust_floor_q80 = np.max(
                np.stack([np.minimum.reduce([q80_next6[:, k], q80_next6[:, k + 1], q80_next6[:, k + 2]]) for k in range(4)], axis=1),
                axis=1,
            )
            outs.append({
                "surv_score": surv_sc.astype(np.float32),
                "early30_prob": early30_prob.astype(np.float32),
                "sust_prob": sust_p.astype(np.float32),
                "q_fan": q_kwh.astype(np.float32),
                "q_reac": r_kvarh.astype(np.float32),
                "q80_sust_floor": sust_floor_q80.astype(np.float32),
            })
    return outs


def train_and_score_ensemble(X_tr, yf_tr, yr_tr, vh_tr, yb_tr, ys_tr, sw_tr, X_evals, epochs=18, batch_size=256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-4)
    X_tr_n = (X_tr - mean) / std
    X_evals_n = [(X_ev - mean) / std for X_ev in X_evals]

    seed_runs = [
        _train_single_seed(sd, X_tr_n, yf_tr, yr_tr, vh_tr, yb_tr, ys_tr, sw_tr, X_evals_n, epochs, batch_size, device)
        for sd in SEEDS
    ]
    merged = []
    for ev_idx in range(len(X_evals)):
        keys = seed_runs[0][ev_idx].keys()
        merged.append({
            k: np.mean([run[ev_idx][k] for run in seed_runs], axis=0).astype(np.float32)
            for k in keys
        })
    return merged


def main() -> None:
    times, usage, lag_q, channels = load_channels()
    t_to_i = {t: idx for idx, t in enumerate(times)}
    bundle = {}

    for m in MONTHS:
        cal_start = datetime(2018, m - 1, 1)
        sc_start = datetime(2018, m, 1)
        sc_end = datetime(2018, m + 1, 1)
        tr_stop, cal_stop, sc_stop = times.index(cal_start), times.index(sc_start), times.index(sc_end)
        thresh = float(np.quantile(usage[:tr_stop], 0.95, method="inverted_cdf"))
        tr_rows, _ = build_period(times, usage, thresh, 0, tr_stop)
        cal_rows, _ = build_period(times, usage, thresh, tr_stop, cal_stop)
        sc_rows, _ = build_period(times, usage, thresh, cal_stop, sc_stop)

        X_tr, yf_tr, yr_tr, vh_tr, yb_tr, ys_tr, sw_tr = make_windows(
            channels, usage, lag_q, tr_rows, t_to_i, thresh, max_valid_idx=tr_stop
        )
        X_cal, *_ = make_windows(channels, usage, lag_q, cal_rows, t_to_i, thresh, max_valid_idx=cal_stop)
        X_sc, *_ = make_windows(channels, usage, lag_q, sc_rows, t_to_i, thresh, max_valid_idx=sc_stop)
        out_cal, out_sc = train_and_score_ensemble(X_tr, yf_tr, yr_tr, vh_tr, yb_tr, ys_tr, sw_tr, [X_cal, X_sc])
        for split, out in (("cal", out_cal), ("score", out_sc)):
            for k, v in out.items():
                bundle[f"m{m:02d}_{split}_{k}"] = v
        print(f"ChronosSteelNet v2 walk-forward month {m:02d} done")

    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    thresh = float(np.quantile(usage[:tr_end], 0.95, method="inverted_cdf"))
    tr_rows, _ = build_period(times, usage, thresh, 0, tr_end)
    va_rows, _ = build_period(times, usage, thresh, tr_end, val_end)
    te_rows, _ = build_period(times, usage, thresh, val_end, len(times))

    X_tr, yf_tr, yr_tr, vh_tr, yb_tr, ys_tr, sw_tr = make_windows(
        channels, usage, lag_q, tr_rows, t_to_i, thresh, max_valid_idx=tr_end
    )
    X_va, yf_va, *_ = make_windows(channels, usage, lag_q, va_rows, t_to_i, thresh, max_valid_idx=val_end)
    X_te, yf_te, *_ = make_windows(channels, usage, lag_q, te_rows, t_to_i, thresh, max_valid_idx=len(times))
    out_va, out_te = train_and_score_ensemble(X_tr, yf_tr, yr_tr, vh_tr, yb_tr, ys_tr, sw_tr, [X_va, X_te], epochs=20)
    for split, out in (("val", out_va), ("test", out_te)):
        for k, v in out.items():
            bundle[f"holdout_{split}_{k}"] = v

    q_te = out_te["q_fan"]
    non_crossing_ok = bool(np.all(np.diff(q_te, axis=-1) >= -1e-5))
    next15_actual = yf_te[:, 0]
    cov_10_90 = float(np.mean((next15_actual >= q_te[:, 0, 0]) & (next15_actual <= q_te[:, 0, 3])))
    mae_q50_next15 = float(np.mean(np.abs(next15_actual - q_te[:, 0, 1])))

    Path("results").mkdir(exist_ok=True)
    np.savez_compressed("results/tcn_predictions.npz", **bundle)
    summary = {
        "architecture": "ChronosSteelNet v2 (Dilated TCN + rFFT Spectral Block + 4-Head Self-Attention, 16ch Multi-Day)",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "in_channels": int(channels.shape[1]),
        "seq_len": SEQ_LEN,
        "horizons_steps": HORIZONS,
        "quantiles": list(QUANTILES),
        "monotonic_non_crossing_verified": non_crossing_ok,
        "test_next15_q50_mae_kwh": round(mae_q50_next15, 3),
        "test_next15_q10_q90_coverage": round(cov_10_90, 4),
        "val_surv_mean": float(out_va["surv_score"].mean()),
        "test_surv_mean": float(out_te["surv_score"].mean()),
        "test_q80_next15_mean_kwh": float(q_te[:, 0, 2].mean()),
    }
    Path("results/tcn_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("ChronosSteelNet v2 summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
