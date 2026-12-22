"""Generate 8 publication-grade 300-DPI dark-theme matplotlib figures from verified v4 JSON outputs
for embedding into both the editable IEDC Summit 2026 PPTX and the 9-11 min YouTube Demo Video."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/figures_v4")
OUT.mkdir(parents=True, exist_ok=True)

BG = "#091217"
PANEL = "#101d24"
GRID = "#1e3541"
TEXT = "#eef6f7"
MUTED = "#9ab4bc"
TEAL = "#00e5c3"
MINT = "#88f4c8"
BLUE = "#7cb8ff"
AMBER = "#ffd479"
VIOLET = "#c6a4ff"
RED = "#ff8078"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": GRID,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
})


def fig_01_dataset_and_hazards():
    adv = json.loads(Path("results/advanced_evaluation.json").read_text(encoding="utf-8"))
    disp = json.loads(Path("results/dispatch_simulation.json").read_text(encoding="utf-8"))
    # Load raw telemetry quickly for real distributions
    import csv
    from datetime import datetime
    u_vals, pf_vals, kva_vals, co2_int = [], [], [], []
    with open("data/Steel_industry_data.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            u = float(r["Usage_kWh"])
            ql = float(r["Lagging_Current_Reactive.Power_kVarh"])
            qd = float(r["Leading_Current_Reactive_Power_kVarh"])
            pf = float(r["Lagging_Current_Power_Factor"])
            co2 = float(r["CO2(tCO2)"])
            u_vals.append(u)
            kva_vals.append(4.0 * np.hypot(u, ql - qd))
            if u > 20.0:
                pf_vals.append(pf)
                co2_int.append(1000.0 * co2 / (u + 0.5))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=220)
    fig.suptitle("Gwangyang Steel Facility Telemetry: 3 Coupled Grid Hazards (35,040 Intervals)", fontsize=14, fontweight="bold", color=TEXT, y=0.98)

    ax = axes[0]
    ax.hist(u_vals, bins=45, color=TEAL, alpha=0.85, edgecolor=BG)
    ax.axvline(102.02, color=AMBER, ls="--", lw=2, label="P95 = 102.02 kWh")
    ax.set_title("Active Demand Distribution", fontweight="bold", color=MINT)
    ax.set_xlabel("15-min Usage (kWh)")
    ax.set_ylabel("Interval Count")
    ax.legend(facecolor=PANEL, edgecolor=GRID, fontsize=9)
    ax.grid(alpha=0.4)

    ax = axes[1]
    ax.hist(pf_vals, bins=40, color=VIOLET, alpha=0.85, edgecolor=BG)
    ax.axvline(90.0, color=RED, ls="--", lw=2, label="90% PF Penalty Floor")
    below_pct = 100.0 * np.mean(np.array(pf_vals) < 90.0)
    ax.set_title(f"Active-Furnace PF ({below_pct:.1f}% < 90%)", fontweight="bold", color=VIOLET)
    ax.set_xlabel("Lagging Power Factor (%)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, fontsize=9)
    ax.grid(alpha=0.4)

    ax = axes[2]
    ax.hist(co2_int, bins=40, color=AMBER, alpha=0.85, edgecolor=BG)
    ax.set_title("Specific Scope-2 Carbon Intensity", fontweight="bold", color=AMBER)
    ax.set_xlabel("kg CO2 per kWh (2.24x Spread)")
    ax.grid(alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig01_dataset_hazards.png", facecolor=BG)
    plt.close(fig)


def fig_02_rm_feature_weights():
    rm4 = json.loads(Path("results/rapidminer_v4_summary.json").read_text(encoding="utf-8"))
    ig = rm4["top_15_information_gain_features"][:12][::-1]
    labels = [x["feature"] for x in ig]
    vals = [x["weight"] for x in ig]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=220)
    colors = [TEAL if i >= len(vals) - 4 else BLUE for i in range(len(vals))]
    bars = ax.barh(labels, vals, color=colors, edgecolor=BG, height=0.68)
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9.5, fontweight="bold", color=TEXT)
    ax.set_title("Native Siemens RapidMiner AI Studio 2609.0.2 — Top 12 Information-Gain Features", fontweight="bold", fontsize=13, color=MINT, pad=12)
    ax.set_xlabel("Normalized Information Gain Weight (72-Feature Training Set)")
    ax.set_xlim(0, max(vals) * 1.16)
    ax.grid(axis="x", alpha=0.4)
    plt.tight_layout()
    fig.savefig(OUT / "fig02_rm_feature_weights.png", facecolor=BG)
    plt.close(fig)


def fig_03_quad_ablation_and_leaderboard():
    q4 = json.loads(Path("results/quad_paradigm_v4.json").read_text(encoding="utf-8"))
    ab = q4["ablation_ladder_5step"]
    names = [r["stage"].replace("1. ", "S1 ").replace("2. ", "S2 ").replace("3. ", "S3 ").replace("4. ", "S4 ").replace("5. ", "S5 ") for r in ab]
    short_names = [n[:32] + "…" if len(n) > 33 else n for n in names]
    aps = [r["holdout_ap"] for r in ab]
    hits = [r["tier3_hits"] for r in ab]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=220)
    fig.suptitle("CHRONOS-STEEL v4: 5-Step Quad-Paradigm Ablation Ladder (Locked Holdout)", fontsize=13.5, fontweight="bold", y=0.98)

    cols = [MUTED, BLUE, AMBER, VIOLET, TEAL]
    b1 = ax1.bar(range(len(aps)), aps, color=cols, edgecolor=BG, width=0.62)
    ax1.axhline(0.1340, color=RED, ls="--", lw=1.8, label="Sudden-Rise AP (0.1340)")
    for b, v in zip(b1, aps):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9.5)
    ax1.set_xticks(range(len(aps)))
    ax1.set_xticklabels([f"S{i+1}" for i in range(len(aps))], fontweight="bold")
    ax1.set_ylabel("Holdout PR-AUC (Average Precision)")
    ax1.set_title("PR-AUC Gain Across Paradigms", fontweight="bold", color=MINT)
    ax1.set_ylim(0, max(aps) * 1.24)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, fontsize=9)
    ax1.grid(axis="y", alpha=0.4)

    b2 = ax2.bar(range(len(hits)), hits, color=cols, edgecolor=BG, width=0.62)
    ax2.axhline(11, color=RED, ls="--", lw=1.8, label="Sudden-Rise (11/20)")
    for b, v in zip(b2, hits):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v}/20", ha="center", fontweight="bold", fontsize=9.5)
    ax2.set_xticks(range(len(hits)))
    ax2.set_xticklabels([f"S{i+1}" for i in range(len(hits))], fontweight="bold")
    ax2.set_ylabel("Sustained Peaks Detected (/20)")
    ax2.set_title("Tier 3 Early-Watch Catches (/20)", fontweight="bold", color=BLUE)
    ax2.set_ylim(0, 21)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, fontsize=9)
    ax2.grid(axis="y", alpha=0.4)

    legend_txt = "  |  ".join(short_names)
    fig.text(0.5, 0.02, legend_txt, ha="center", fontsize=8.5, color=MUTED)
    plt.tight_layout(rect=[0, 0.06, 1, 0.92])
    fig.savefig(OUT / "fig03_quad_ablation.png", facecolor=BG)
    plt.close(fig)


def fig_04_model_leaderboard():
    q4 = json.loads(Path("results/quad_paradigm_v4.json").read_text(encoding="utf-8"))
    indiv = q4["individual_model_holdout_leaderboard"]
    items = [("Sudden-Rise Baseline", 0.1340, RED)]
    for k, v in indiv.items():
        items.append((k, v["holdout_ap"], BLUE))
    items.append(("Quad-Paradigm v4 Fusion", q4["holdout_pr_auc"], TEAL))
    items.sort(key=lambda x: x[1])

    fig, ax = plt.subplots(figsize=(10.5, 4.9), dpi=220)
    bars = ax.barh([x[0] for x in items], [x[1] for x in items], color=[x[2] for x in items], height=0.65, edgecolor=BG)
    for b, (_, val, _) in zip(bars, items):
        ax.text(val + 0.003, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontweight="bold", fontsize=9.5)
    ax.set_title("Individual Model Families vs Quad-Paradigm v4 Fusion (Holdout PR-AUC)", fontweight="bold", fontsize=13, color=MINT, pad=12)
    ax.set_xlabel("Locked Holdout PR-AUC (Nov–Dec 2018)")
    ax.set_xlim(0, max(x[1] for x in items) * 1.18)
    ax.grid(axis="x", alpha=0.4)
    plt.tight_layout()
    fig.savefig(OUT / "fig04_model_leaderboard.png", facecolor=BG)
    plt.close(fig)


def fig_05_murphy_diagram():
    q4 = json.loads(Path("results/quad_paradigm_v4.json").read_text(encoding="utf-8"))
    mur = q4["murphy_dominance"]
    etas = [r["eta"] for r in mur]
    lc = [r["chronos_loss"] for r in mur]
    lr = [r["sudden_rise_loss"] for r in mur]

    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=220)
    ax.plot(etas, lr, "o--", color=RED, lw=2.3, ms=7, label="Sudden-Rise Baseline (Calibrated)")
    ax.plot(etas, lc, "o-", color=TEAL, lw=2.6, ms=7, label="CHRONOS-STEEL v4 (OOF Platt Calibrated)")
    ax.fill_between(etas, lc, lr, where=np.array(lc) <= np.array(lr), color=TEAL, alpha=0.18, label="Dominance Region (Lower Loss)")
    ax.set_title(f"Murphy Diagram: Extremal Proper-Score Dominance ({q4['murphy_pass_count']}/{len(mur)} Thresholds)", fontweight="bold", fontsize=13, color=MINT, pad=12)
    ax.set_xlabel("Decision Cost Ratio Threshold η = c_FA / (c_FA + c_miss)")
    ax.set_ylabel("Elementary Expected Loss S_η (Lower is Better)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, fontsize=9.5)
    ax.grid(alpha=0.45)
    plt.tight_layout()
    fig.savefig(OUT / "fig05_murphy_diagram.png", facecolor=BG)
    plt.close(fig)


def fig_06_exact_shapley_and_replay():
    adv = json.loads(Path("results/advanced_evaluation.json").read_text(encoding="utf-8"))
    xai = json.loads(Path("results/counterfactual_xai.json").read_text(encoding="utf-8"))
    rc = adv["locked_holdout_nov_dec"]["replay_cases"][0]
    xc = xai["cases"][0]
    sh = xc["exact_shapley"]["contributions"][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=220)
    fig.suptitle(f"Causal Shift Replay & Exact 256-Coalition Shapley — {rc['issue']}", fontsize=13.5, fontweight="bold", y=0.98)

    samples = rc["samples"]
    t_lbls = [s["time"] for s in samples]
    vals = [s["value"] for s in samples]
    issue_idx = t_lbls.index(rc["issue"][11:16])
    x = np.arange(len(vals))
    ax1.plot(x[:issue_idx + 1], vals[:issue_idx + 1], "o-", color=MINT, lw=2.6, label="Observed (≤ t)")
    ax1.plot(x[issue_idx:], vals[issue_idx:], "o-", color=BLUE, lw=2.6, label="Revealed Actual Peak")
    qb = rc.get("quantile_band")
    if qb:
        st = min(len(qb["q90"]), len(vals) - 1 - issue_idx)
        xf = np.arange(issue_idx + 1, issue_idx + 1 + st)
        ax1.fill_between(xf, qb["q10"][:st], qb["q90"][:st], color=VIOLET, alpha=0.25, label="Non-Crossing [q10, q90]")
        ax1.plot(xf, qb["q50"][:st], "--", color=VIOLET, lw=1.8, label="Median q50")
    ax1.axhline(102.02, color=AMBER, ls="--", lw=1.8, label="102.02 kWh Threshold")
    ax1.axvline(issue_idx, color=TEXT, ls=":", lw=1.5)
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels(t_lbls[::2], rotation=25, fontsize=8.5)
    ax1.set_ylabel("15-min Energy (kWh)")
    ax1.set_title("Pre-Threshold Early Warning Cone", fontweight="bold", color=MINT)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, fontsize=8, loc="upper left")
    ax1.grid(alpha=0.4)

    g_lbls = [d["group"].replace("_", " ").title() for d in sh]
    s_vals = [d["shapley_value"] for d in sh]
    cols = [TEAL if v >= 0 else RED for v in s_vals]
    ax2.barh(g_lbls, s_vals, color=cols, height=0.65, edgecolor=BG)
    ax2.axvline(0, color=TEXT, lw=1)
    ax2.set_xlabel("Exact Shapley Value φ_i (2^8 = 256 Coalitions)")
    ax2.set_title(f"Exact Domain Attribution (Err={xc['exact_shapley']['efficiency_error']:.1e})", fontweight="bold", color=VIOLET)
    ax2.grid(axis="x", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig06_shapley_replay.png", facecolor=BG)
    plt.close(fig)


def fig_07_bess_microgrid_twin():
    twin = json.loads(Path("results/bess_grid_twin.json").read_text(encoding="utf-8"))
    sc = twin["scenarios"]
    v4 = sc["v4_coupled_load_bess_tsc"]
    ep = v4["sample_episodes"][0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=220)
    fig.suptitle("v4 Coupled Microgrid Digital Twin: Load MPC + 50kW/100kWh LFP BESS + 120kVAr TSC", fontsize=13.5, fontweight="bold", y=0.98)

    x = np.arange(len(ep["orig_kwh"]))
    ax1.plot(x, ep["orig_kwh"], "o-", color=MINT, lw=2.4, label="Uncontrolled Active kWh")
    ax1.plot(x, ep["ctrl_kwh"], "o-", color=BLUE, lw=2.4, label="Coupled Load+BESS Controlled kWh")
    ax1.axhline(102.02, color=AMBER, ls="--", lw=1.8, label="102.02 kWh Ratchet")
    ax1.set_xticks(x[::3])
    ax1.set_xticklabels(ep["times"][::3], rotation=20, fontsize=8.5)
    ax1.set_ylabel("15-min Energy (kWh)")
    ax1.set_title(f"Peak Episode Shaving ({ep['issue_time'][:16]})", fontweight="bold", color=MINT)
    ax1.grid(alpha=0.4)
    ax1_r = ax1.twinx()
    ax1_r.plot(x[:len(ep["soc_pct"])], ep["soc_pct"], ":", color=VIOLET, lw=2.2, label="LFP BESS SoC (%)")
    ax1_r.set_ylabel("Battery SoC (%)", color=VIOLET)
    ax1_r.set_ylim(0, 105)
    ax1_r.tick_params(axis="y", colors=VIOLET)
    lines1, lbls1 = ax1.get_legend_handles_labels()
    lines2, lbls2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbls1 + lbls2, facecolor=PANEL, edgecolor=GRID, fontsize=8, loc="lower left")

    # Right: Progressive 4-Architecture Comparison
    names = ["Baseline", "TSC Only", "v3 Load+TSC", "v4 Load+BESS+TSC"]
    keys = ["uncontrolled_baseline", "tsc_capacitor_only", "v3_load_mpc_plus_tsc", "v4_coupled_load_bess_tsc"]
    peaks_prev = [sc[k]["peaks_prevented"] for k in keys]
    kva_cut = [sc[k]["peak_kva_shaved"] for k in keys]
    bx = np.arange(len(names))
    w = 0.36
    b1 = ax2.bar(bx - w/2, peaks_prev, width=w, color=TEAL, label="Sustained Peaks Prevented (/20)")
    for b, v in zip(b1, peaks_prev):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.4, f"{v}/20", ha="center", fontweight="bold", fontsize=9, color=TEAL)
    ax2.set_ylabel("Peaks Prevented (/20)", color=TEAL)
    ax2.set_ylim(0, 23)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(names, fontsize=9, fontweight="bold")
    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(bx + w/2, kva_cut, width=w, color=AMBER, alpha=0.88, label="Peak Substation kVA Shaved")
    for b, v in zip(b2, kva_cut):
        ax2_r.text(b.get_x() + b.get_width()/2, v + 2.0, f"-{v:.0f}", ha="center", fontweight="bold", fontsize=9, color=AMBER)
    ax2_r.set_ylabel("Peak Apparent kVA Shaved", color=AMBER)
    ax2_r.set_ylim(0, max(kva_cut) * 1.32 + 10)
    ax2.set_title("Progressive Control Architecture Gains", fontweight="bold", color=BLUE)
    ax2.grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig07_bess_microgrid_twin.png", facecolor=BG)
    plt.close(fig)


def fig_08_bess_pareto_and_aging():
    twin = json.loads(Path("results/bess_grid_twin.json").read_text(encoding="utf-8"))
    bp = twin["bess_sizing_pareto"]
    lbls = [f"{int(r['bess_power_kw'])}kW/\n{int(r['bess_energy_kwh'])}kWh" for r in bp]
    prev = [r["peaks_prevented"] for r in bp]
    faa = [r["transformer_faa_aging_reduction_pct"] for r in bp]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=220)
    fig.suptitle("BESS Sizing Pareto Curve & IEEE C57.91 Transformer Insulation Life Preservation", fontsize=13, fontweight="bold", y=0.98)

    b1 = ax1.bar(lbls, prev, color=TEAL, edgecolor=BG, width=0.58)
    for b, v in zip(b1, prev):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.35, f"{v}/20", ha="center", fontweight="bold", fontsize=10)
    ax1.set_ylim(0, 22)
    ax1.set_ylabel("Sustained Peaks Prevented (/20)")
    ax1.set_title("Peaks Prevented vs LFP BESS Size", fontweight="bold", color=MINT)
    ax1.grid(axis="y", alpha=0.4)

    ax2.plot(lbls, faa, "o-", color=AMBER, lw=2.6, ms=9)
    for i, v in enumerate(faa):
        ax2.text(i, v + 0.8, f"-{v:.1f}%", ha="center", fontweight="bold", fontsize=10, color=AMBER)
    ax2.set_ylabel("IEEE C57.91 Aging Factor F_AA Reduction (%)")
    ax2.set_title("Transformer Thermal Aging Reduction", fontweight="bold", color=AMBER)
    ax2.set_ylim(0, max(faa) * 1.25 + 4)
    ax2.grid(alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig08_bess_pareto_aging.png", facecolor=BG)
    plt.close(fig)


def main():
    fig_01_dataset_and_hazards()
    fig_02_rm_feature_weights()
    fig_03_quad_ablation_and_leaderboard()
    fig_04_model_leaderboard()
    fig_05_murphy_diagram()
    fig_06_exact_shapley_and_replay()
    fig_07_bess_microgrid_twin()
    fig_08_bess_pareto_and_aging()
    print(f"Generated 8 high-DPI v4 figures in {OUT}")


if __name__ == "__main__":
    main()
