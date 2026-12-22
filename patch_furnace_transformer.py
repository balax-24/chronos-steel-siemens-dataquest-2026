"""PatchFurnaceTransformer v4 (CUDA):
Multi-Resolution Patch-Tokenized Transformer (PatchTST-inspired: fine 4-slot / 1h patches +
coarse 16-slot / 4h trend patches) with:
  1. Rotary Positional Embeddings (RoPE) for shift-invariant furnace cycle attention
  2. AC-Phasor Regime FiLM Conditioning (modulates attention by current kVA / PF / CO2 / overtime state)
  3. Dual-Paradigm Focal + Pairwise PR-AUC Ranking Surrogate Loss
  4. Competing-Risks Discrete-Time Survival Hazard + Hard-Negative Transient Spike Discriminator
  5. Monotonic Non-Crossing 16-Step Active Quantile Fan (q10..q95) + Reactive Power Co-Forecast

Strictly causal: every sequence window at index `i` uses ONLY readings at `<= i`,
and channel normalization statistics are fit strictly on `< train_stop`.
"""

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from peak_warning import TRAIN_END, VALIDATION_END, build_period
from temporal_tcn import HORIZONS, LEAD_WEIGHTS, MONTHS, QUANTILES, SEQ_LEN, load_channels, set_seed

SEEDS = (42, 108)


def apply_rope(q: torch.Tensor, k: torch.Tensor):
    """Apply Rotary Positional Embedding (RoPE) to (B, H, T, D) query/key tensors."""
    _, _, t, d = q.shape
    half = d // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=q.device, dtype=q.dtype) / max(1, half)
    )
    pos = torch.arange(t, device=q.device, dtype=q.dtype)
    angles = torch.outer(pos, freqs)  # (T, half)
    cos = angles.cos().unsqueeze(0).unsqueeze(0)
    sin = angles.sin().unsqueeze(0).unsqueeze(0)

    def rotate(x):
        x1, x2 = x[..., :half], x[..., half:2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return rotate(q), rotate(k)


class RoPEEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.14):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_rope(q, k)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = self.drop(F.softmax(attn, dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class PatchFurnaceTransformer(nn.Module):
    """Multi-Resolution PatchTST + RoPE + AC-Phasor FiLM + Survival & Non-Crossing Quantile Heads."""

    def __init__(self, in_ch: int = 16, d_model: int = 72, n_heads: int = 4, dropout: float = 0.16):
        super().__init__()
        # Fine patches: 1-hour (4 slots) -> 24 tokens
        self.fine_patch = nn.Conv1d(in_ch, d_model, kernel_size=4, stride=4)
        # Coarse patches: 4-hour (16 slots) -> 6 tokens
        self.coarse_patch = nn.Conv1d(in_ch, d_model, kernel_size=16, stride=16)
        self.token_type = nn.Parameter(torch.zeros(1, 2, d_model))
        nn.init.normal_(self.token_type, std=0.02)

        # Dual-stream encoder (3 RoPE blocks)
        self.blocks = nn.ModuleList([RoPEEncoderBlock(d_model, n_heads, dropout) for _ in range(3)])
        self.norm_out = nn.LayerNorm(d_model)

        # AC-Phasor & Current-State FiLM Conditioning (last timestep -> scale & shift!)
        self.film_net = nn.Sequential(
            nn.Linear(in_ch, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * d_model),
        )

        # Short-horizon raw convolutional skip (last 8 slots = 2h micro-ramps / tap-dips)
        self.micro_conv = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=3, padding=0),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

        # Spectral rFFT harmonic encoder on latest 4h (16 slots) active + reactive
        self.spec_mlp = nn.Sequential(
            nn.Linear(18, 32),
            nn.GELU(),
        )

        fused_dim = d_model * 2 + 32 + 32 + in_ch
        self.shared = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Heads:
        # 1. Non-crossing 16-step active quantile tube (q10 + positive softplus increments)
        self.q_head = nn.Linear(128, HORIZONS * len(QUANTILES))
        # 2. Reactive lagging power 16-step co-forecast
        self.reac_head = nn.Linear(128, HORIZONS)
        # 3. Competing-risks discrete survival hazard (+15, +30, +45, +60 min sustained onset)
        self.surv_head = nn.Linear(128, 4)
        # 4. Sustained-vs-transient discriminator
        self.sust_head = nn.Linear(128, 1)
        # 5. Early 30–60 min sustained onset specialist head
        self.early30_head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor):
        # x: (B, L=96, C=16)
        xt = x.transpose(1, 2)  # (B, C, L)
        p_fine = self.fine_patch(xt).transpose(1, 2) + self.token_type[:, 0:1, :]     # (B, 24, D)
        p_coarse = self.coarse_patch(xt).transpose(1, 2) + self.token_type[:, 1:2, :] # (B, 6, D)
        tokens = torch.cat([p_coarse, p_fine], dim=1)  # (B, 30, D)

        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm_out(tokens)

        # FiLM modulation driven by latest strictly observed state x[:, -1, :]
        last_state = x[:, -1, :]
        gamma_beta = self.film_net(last_state)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        fine_pool = tokens[:, -1, :] * (1.0 + 0.35 * torch.tanh(gamma)) + 0.35 * beta
        mean_pool = tokens.mean(dim=1)

        micro = self.micro_conv(xt[:, :, -8:]).squeeze(-1)  # (B, 32)
        # Causal 4-hour rFFT magnitude spectrum of active (ch 0) & lagging reactive (ch 1)
        fft_u = torch.fft.rfft(xt[:, 0, -16:] - xt[:, 0, -16:].mean(dim=-1, keepdim=True)).abs()
        fft_q = torch.fft.rfft(xt[:, 1, -16:] - xt[:, 1, -16:].mean(dim=-1, keepdim=True)).abs()
        spec = self.spec_mlp(torch.log1p(torch.cat([fft_u, fft_q], dim=-1)))

        h = self.shared(torch.cat([fine_pool, mean_pool, micro, spec, last_state], dim=-1))

        raw_q = self.q_head(h).view(-1, HORIZONS, len(QUANTILES))
        q_base = raw_q[..., :1]
        q_deltas = F.softplus(raw_q[..., 1:])
        q_fan = torch.cat([q_base, q_base + torch.cumsum(q_deltas, dim=-1)], dim=-1)

        reac = self.reac_head(h)
        surv_logits = self.surv_head(h)
        sust_logit = self.sust_head(h).squeeze(-1)
        early30_logit = self.early30_head(h).squeeze(-1)
        return q_fan, reac, surv_logits, sust_logit, early30_logit


def pairwise_rank_loss(logits: torch.Tensor, y_bin: torch.Tensor) -> torch.Tensor:
    """Differentiable pairwise logistic ranking loss (directly optimizes PR-AUC / ROC-AUC ordering!)."""
    pos = logits[y_bin > 0.5]
    neg = logits[y_bin <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return torch.tensor(0.0, device=logits.device)
    if neg.numel() > 256:
        idx = torch.randperm(neg.numel(), device=logits.device)[:256]
        neg = neg[idx]
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)  # (P, N)
    return F.softplus(-diff).mean()


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 1.8, pos_weight: float = 10.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, p, 1.0 - p)
    w = torch.where(targets > 0.5, pos_weight, 1.0)
    return (w * ((1.0 - pt) ** gamma) * bce).mean()


def build_targets(usage_arr, lagq_arr, indices, threshold: float):
    y_q = np.zeros((len(indices), HORIZONS), dtype=np.float32)
    y_reac = np.zeros((len(indices), HORIZONS), dtype=np.float32)
    y_surv = np.zeros((len(indices), 4), dtype=np.float32)
    y_sust = np.zeros(len(indices), dtype=np.float32)
    y_trans = np.zeros(len(indices), dtype=np.float32)
    y_early30 = np.zeros(len(indices), dtype=np.float32)

    n = len(usage_arr)
    for k, i in enumerate(indices):
        end_h = min(n, i + 1 + HORIZONS)
        seg = usage_arr[i + 1:end_h]
        y_q[k, :len(seg)] = seg
        qseg = lagq_arr[i + 1:end_h]
        y_reac[k, :len(qseg)] = qseg
        if i + 7 < n:
            hit_any = False
            for step in range(4):
                j = i + 1 + step
                if usage_arr[j - 1] < threshold <= float(np.min(usage_arr[j:j + 3])):
                    y_surv[k, step] = 1.0
                    hit_any = True
                    if step >= 1:
                        y_early30[k] = 1.0
            if hit_any:
                y_sust[k] = 1.0
            elif float(np.max(usage_arr[i + 1:i + 5])) >= threshold:
                y_trans[k] = 1.0
    return y_q, y_reac, y_surv, y_sust, y_trans, y_early30


def make_windows(norm_ch: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.stack([norm_ch[i - SEQ_LEN + 1:i + 1] for i in indices], axis=0).astype(np.float32)


def train_and_predict(
    channels, usage_arr, lagq_arr,
    tr_idx, val_idx, te_idx,
    threshold: float, device: torch.device,
    epochs: int = 16, batch_size: int = 256,
    extra_eval_idx=None,
):
    # Strictly causal normalization fit ONLY on `< max(tr_idx)`
    tr_max = int(np.max(tr_idx))
    mu = channels[:tr_max + 1].mean(axis=0, keepdims=True)
    sd = np.maximum(1e-4, channels[:tr_max + 1].std(axis=0, keepdims=True))
    norm_ch = np.clip((channels - mu) / sd, -8.0, 8.0)

    X_tr = make_windows(norm_ch, tr_idx)
    y_q_tr, y_reac_tr, y_surv_tr, y_sust_tr, y_trans_tr, y_e30_tr = build_targets(
        usage_arr, lagq_arr, tr_idx, threshold
    )

    u_scale = float(max(1.0, np.std(usage_arr[:tr_max + 1])))
    u_mean = float(np.mean(usage_arr[:tr_max + 1]))
    q_scale = float(max(1.0, np.std(lagq_arr[:tr_max + 1])))
    q_mean = float(np.mean(lagq_arr[:tr_max + 1]))

    ds = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy((y_q_tr - u_mean) / u_scale),
        torch.from_numpy((y_reac_tr - q_mean) / q_scale),
        torch.from_numpy(y_surv_tr),
        torch.from_numpy(y_sust_tr),
        torch.from_numpy(y_trans_tr),
        torch.from_numpy(y_e30_tr),
    )

    eval_sets = [("val", val_idx), ("test", te_idx)]
    if extra_eval_idx is not None:
        for nm, arr in extra_eval_idx.items():
            eval_sets.append((nm, arr))
    eval_X = {nm: torch.from_numpy(make_windows(norm_ch, idx)).to(device) for nm, idx in eval_sets}
    agg = {
        nm: {
            "q_fan": np.zeros((len(idx), HORIZONS, len(QUANTILES)), dtype=np.float32),
            "reac": np.zeros((len(idx), HORIZONS), dtype=np.float32),
            "surv_score": np.zeros(len(idx), dtype=np.float32),
            "sust_prob": np.zeros(len(idx), dtype=np.float32),
            "early30_prob": np.zeros(len(idx), dtype=np.float32),
        }
        for nm, idx in eval_sets
    }

    q_tens = torch.tensor(QUANTILES, device=device, dtype=torch.float32).view(1, 1, -1)
    lw_tens = torch.tensor(LEAD_WEIGHTS, device=device, dtype=torch.float32).view(1, 4)

    for seed in SEEDS:
        set_seed(seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
        model = PatchFurnaceTransformer(in_ch=channels.shape[1], d_model=72, n_heads=4, dropout=0.16).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        model.train()
        for ep in range(epochs):
            for xb, yqb, yrb, ysvb, ysub, ytrb, ye30b in loader:
                xb = xb.to(device)
                yqb = yqb.to(device)
                yrb = yrb.to(device)
                ysvb = ysvb.to(device)
                ysub = ysub.to(device)
                ytrb = ytrb.to(device)
                ye30b = ye30b.to(device)

                opt.zero_grad(set_to_none=True)
                q_fan, reac, surv_l, sust_l, e30_l = model(xb)

                # Pinball loss for non-crossing quantile fan
                err = yqb.unsqueeze(-1) - q_fan
                pinball = torch.maximum(q_tens * err, (q_tens - 1.0) * err).mean()
                reac_loss = F.smooth_l1_loss(reac, yrb)

                # Competing-risks weighted focal survival + hard-negative discrimination
                l_surv = (focal_bce_loss(surv_l, ysvb, gamma=1.5, pos_weight=14.0) * lw_tens.mean())
                any_sust = (ysvb.sum(dim=1) > 0.5).float()
                l_rank = pairwise_rank_loss(surv_l.max(dim=1).values, any_sust)

                # Hard-negative focus on transient spikes (weight 3.0)
                mask_hn = (ysub > 0.5) | (ytrb > 0.5)
                if mask_hn.any():
                    l_sust = F.binary_cross_entropy_with_logits(sust_l[mask_hn], ysub[mask_hn])
                else:
                    l_sust = torch.tensor(0.0, device=device)
                l_e30 = focal_bce_loss(e30_l, ye30b, gamma=1.5, pos_weight=16.0)

                loss = 0.70 * pinball + 0.25 * reac_loss + 1.15 * l_surv + 0.40 * l_rank + 0.45 * l_sust + 0.45 * l_e30
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            for nm, x_ev in eval_X.items():
                qf_list, r_list, sv_list, su_list, e3_list = [], [], [], [], []
                for start in range(0, len(x_ev), 1024):
                    xb = x_ev[start:start + 1024]
                    qf, rc, svl, sul, e3l = model(xb)
                    qf_list.append((qf.cpu().numpy() * u_scale + u_mean))
                    r_list.append((rc.cpu().numpy() * q_scale + q_mean))
                    p_sv = torch.sigmoid(svl).cpu().numpy()
                    # Competing-risk survival probability: 1 - prod(1 - w_s * p_s)
                    sv_score = 1.0 - np.prod(1.0 - np.clip(p_sv, 0.0, 0.99), axis=1)
                    sv_list.append(sv_score)
                    su_list.append(torch.sigmoid(sul).cpu().numpy())
                    e3_list.append(torch.sigmoid(e3l).cpu().numpy())
                w = 1.0 / len(SEEDS)
                agg[nm]["q_fan"] += w * np.concatenate(qf_list, axis=0)
                agg[nm]["reac"] += w * np.concatenate(r_list, axis=0)
                agg[nm]["surv_score"] += w * np.concatenate(sv_list, axis=0)
                agg[nm]["sust_prob"] += w * np.concatenate(su_list, axis=0)
                agg[nm]["early30_prob"] += w * np.concatenate(e3_list, axis=0)
    return agg


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PatchFurnaceTransformer v4 on device: {device}", flush=True)
    times, usage, lag_q, channels = load_channels()
    t_to_i = {t: idx for idx, t in enumerate(times)}
    u_arr = np.asarray(usage, dtype=np.float32)
    q_arr = np.asarray(lag_q, dtype=np.float32)

    # 1. Locked Holdout (train Jan-Aug, val Sep-Oct, test Nov-Dec)
    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    th_ho = float(np.quantile(u_arr[:tr_end], 0.95, method="inverted_cdf"))
    tr_r, _ = build_period(times, usage, th_ho, 0, tr_end)
    va_r, _ = build_period(times, usage, th_ho, tr_end, val_end)
    te_r, _ = build_period(times, usage, th_ho, val_end, len(times))

    itr = np.asarray([t_to_i[datetime.fromisoformat(r["issue_time"])] for r in tr_r], dtype=int)
    iva = np.asarray([t_to_i[datetime.fromisoformat(r["issue_time"])] for r in va_r], dtype=int)
    ite = np.asarray([t_to_i[datetime.fromisoformat(r["issue_time"])] for r in te_r], dtype=int)

    ho_preds = train_and_predict(
        channels, u_arr, q_arr, itr, iva, ite, th_ho, device, epochs=11, batch_size=512
    )
    out_npz = {}
    for src_nm, dst_nm in (("val", "holdout_val"), ("test", "holdout_test")):
        d = ho_preds[src_nm]
        qf = d["q_fan"]
        q80_floor = np.max(np.min(np.stack([qf[:, k:k + 3, 2] for k in range(4)], axis=1), axis=2), axis=1)
        out_npz[f"{dst_nm}_q_fan"] = qf
        out_npz[f"{dst_nm}_reac"] = d["reac"]
        out_npz[f"{dst_nm}_surv_score"] = d["surv_score"]
        out_npz[f"{dst_nm}_sust_prob"] = d["sust_prob"]
        out_npz[f"{dst_nm}_early30_prob"] = d["early30_prob"]
        out_npz[f"{dst_nm}_q80_sust_floor"] = q80_floor
    print("  Holdout PatchFurnaceTransformer v4 complete!", flush=True)

    # 2. 6-Month Walk-Forward (May-Oct 2018)
    for m in MONTHS:
        cal_start = datetime(2018, m - 1, 1)
        sc_start = datetime(2018, m, 1)
        sc_end = datetime(2018, m + 1, 1) if m < 12 else datetime(2019, 1, 1)
        c_i, s_i, e_i = times.index(cal_start), times.index(sc_start), times.index(sc_end)
        th_m = float(np.quantile(u_arr[:c_i], 0.95, method="inverted_cdf"))
        tr_m, _ = build_period(times, usage, th_m, 0, c_i)
        ca_m, _ = build_period(times, usage, th_m, c_i, s_i)
        sc_m, _ = build_period(times, usage, th_m, s_i, e_i)
        it_m = np.asarray([t_to_i[datetime.fromisoformat(r["issue_time"])] for r in tr_m], dtype=int)
        ic_m = np.asarray([t_to_i[datetime.fromisoformat(r["issue_time"])] for r in ca_m], dtype=int)
        is_m = np.asarray([t_to_i[datetime.fromisoformat(r["issue_time"])] for r in sc_m], dtype=int)
        mp = train_and_predict(channels, u_arr, q_arr, it_m, ic_m, is_m, th_m, device, epochs=9, batch_size=512)
        for src_nm, part_nm in (("val", "cal"), ("test", "score")):
            d = mp[src_nm]
            qf = d["q_fan"]
            q80_floor = np.max(np.min(np.stack([qf[:, k:k + 3, 2] for k in range(4)], axis=1), axis=2), axis=1)
            out_npz[f"m{m:02d}_{part_nm}_surv_score"] = d["surv_score"]
            out_npz[f"m{m:02d}_{part_nm}_sust_prob"] = d["sust_prob"]
            out_npz[f"m{m:02d}_{part_nm}_early30_prob"] = d["early30_prob"]
            out_npz[f"m{m:02d}_{part_nm}_q80_sust_floor"] = q80_floor
        print(f"  Walk-forward fold 2018-{m:02d} complete!", flush=True)

    np.savez_compressed("results/patch_transformer_predictions.npz", **out_npz)

    qf_te = out_npz["holdout_test_q_fan"]
    non_cross = bool(np.all(np.diff(qf_te, axis=-1) >= -1e-4))
    y_next15 = u_arr[ite + 1]
    cov_10_90 = float(np.mean((y_next15 >= qf_te[:, 0, 0]) & (y_next15 <= qf_te[:, 0, 3])))
    mae_q50 = float(np.mean(np.abs(y_next15 - qf_te[:, 0, 1])))
    summary = {
        "architecture": "PatchFurnaceTransformer v4 (Multi-Res PatchTST + RoPE + AC-Phasor FiLM + rFFT + Focal/Rank Loss)",
        "device": str(device),
        "seeds": list(SEEDS),
        "in_channels": int(channels.shape[1]),
        "seq_len": SEQ_LEN,
        "patch_tokens": 30,
        "horizons_steps": HORIZONS,
        "quantiles": list(QUANTILES),
        "monotonic_non_crossing_verified": non_cross,
        "test_next15_q50_mae_kwh": round(mae_q50, 3),
        "test_next15_q10_q90_coverage": round(cov_10_90, 4),
    }
    Path("results/patch_transformer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
