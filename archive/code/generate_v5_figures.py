"""Generate 4 NEW high-DPI v5 publication figures (added to the 8 v4 figures = 12 total!)
for the 20-slide editable IEDC Summit PPTX, Command Center v5, and 12-min YouTube Demo Video."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/figures_v5")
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


def fig_09_hmm_and_causal_graph():
    hmm = json.loads(Path("results/hmm_metallurgy.json").read_text(encoding="utf-8"))
    cd = json.loads(Path("results/causal_discovery.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=220)
    fig.suptitle("Metallurgical Latent-State Discovery (Causal HMM) & Directed Granger Causality", fontsize=13.5, fontweight="bold", y=0.98)

    sts = hmm["states"]
    lbls = [f"S{s['state']}\n{s['name'].replace('_', chr(10)).title()}" for s in sts]
    kwhs = [s["mean_kwh"] for s in sts]
    pfs = [s["mean_pf_pct"] for s in sts]
    cols = [MUTED, BLUE, AMBER, VIOLET, TEAL]
    bars = ax1.bar(lbls, kwhs, color=cols, edgecolor=BG, width=0.62)
    for b, v, pf in zip(bars, kwhs, pfs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f} kWh\n(PF {pf:.0f}%)", ha="center", fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, max(kwhs) * 1.28)
    ax1.set_ylabel("Mean Active Demand (kWh / 15m)")
    ax1.set_title("5-State HMM Emissions (Forward Filter Only)", fontweight="bold", color=MINT)
    ax1.grid(axis="y", alpha=0.4)

    edges = [e for e in cd["directed_edges"] if e["target"] == "Sustained_Peak_Onset"][::-1]
    enm = [e["source"].replace("_", " ") for e in edges]
    ef = [e["granger_f_stat"] for e in edges]
    ete = [e["te_30m_bits"] for e in edges]
    ebars = ax2.barh(enm, ef, color=TEAL, edgecolor=BG, height=0.64)
    for b, fv, tv in zip(ebars, ef, ete):
        ax2.text(fv + 0.6, b.get_y() + b.get_height() / 2, f"F={fv:.1f} (TE={tv:.4f}b)", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, max(ef) * 1.38)
    ax2.set_xlabel("Granger Causality F-Statistic (All FDR q < 1e-6)")
    ax2.set_title("Directed Drivers → Sustained Peak Onset", fontweight="bold", color=BLUE)
    ax2.grid(axis="x", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig09_hmm_granger.png", facecolor=BG)
    plt.close(fig)


def fig_10_penta_ablation_and_crc():
    p5 = json.loads(Path("results/penta_paradigm_v5.json").read_text(encoding="utf-8"))
    crc = json.loads(Path("results/conformal_risk_control.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=220)
    fig.suptitle("CHRONOS-STEEL v5: 6-Step Penta-Paradigm Ablation & Conformal Risk Control (ICLR 2024)", fontsize=13, fontweight="bold", y=0.98)

    ab = p5["ablation_ladder_6step"]
    aps = [r["holdout_ap"] for r in ab]
    cols = [MUTED, BLUE, AMBER, VIOLET, "#48bfff", TEAL]
    b1 = ax1.bar([f"S{i+1}" for i in range(len(aps))], aps, color=cols, edgecolor=BG, width=0.62)
    ax1.axhline(0.1340, color=RED, ls="--", lw=1.8, label="Sudden-Rise AP (0.1340)")
    for b, v in zip(b1, aps):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9)
    ax1.set_ylim(0, max(aps) * 1.24)
    ax1.set_ylabel("Locked Holdout PR-AUC")
    ax1.set_title("6-Step Ablation (72F→HMM80→RM→TCN→Patch→SSM)", fontweight="bold", color=MINT, fontsize=10.5)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, fontsize=8.8)
    ax1.grid(axis="y", alpha=0.4)

    cv = crc["risk_control_curves"]
    als = [r["target_alpha"] for r in cv]
    emp = [r["loo_20peak_miss_risk"] for r in cv]
    ax2.plot(als, als, "--", color=RED, lw=1.8, label="Target Guarantee Line (Risk ≤ α)")
    ax2.plot(als, emp, "o-", color=TEAL, lw=2.6, ms=8, label="Empirical LOO Miss Risk (7/7 PASS)")
    ax2.fill_between(als, emp, als, where=np.array(emp) <= np.array(als), color=TEAL, alpha=0.18)
    ax2.set_xlabel("Target Expected Miss-Risk Bound α")
    ax2.set_ylabel("Empirical Severity-Weighted Miss Risk")
    ax2.set_title("Conformal Risk Control (7/7 Alphas Satisfied)", fontweight="bold", color=BLUE)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, fontsize=8.8)
    ax2.grid(alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig10_penta_crc.png", facecolor=BG)
    plt.close(fig)


def fig_11_ieee1547_4quad_and_extreme():
    sg = json.loads(Path("results/smart_grid_cvar_mpc.json").read_text(encoding="utf-8"))
    noq = sg["pf_paradox_comparison"]["without_q_inverter_v4"]
    wq = sg["pf_paradox_comparison"]["with_ieee1547_4quad_v5"]
    ext = sg["extreme_event_stress_suite"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=220)
    fig.suptitle("IEEE 1547-2018 4-Quadrant PF Paradox Solved & Extreme-Event Resilience", fontsize=13.5, fontweight="bold", y=0.98)

    metrics = ["PF < 90%\nViolations Cut %", "Peak kVA\nShaved (kVA)", "IEEE C57.91\nAging F_AA Cut %"]
    v4_v = [noq["pf_violation_cut_pct"], noq["peak_kva_shaved"], noq["transformer_faa_aging_reduction_pct"]]
    v5_v = [wq["pf_violation_cut_pct"], wq["peak_kva_shaved"], wq["transformer_faa_aging_reduction_pct"]]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax1.bar(x - w/2, v4_v, width=w, color=AMBER, label="Without Q-Inverter (v4)")
    b2 = ax1.bar(x + w/2, v5_v, width=w, color=TEAL, label="IEEE 1547 4-Quad (v5)")
    for b, v in zip(b1, v4_v):
        ax1.text(b.get_x() + b.get_width()/2, v + 1.8, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold", color=AMBER)
    for b, v in zip(b2, v5_v):
        ax1.text(b.get_x() + b.get_width()/2, v + 1.8, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold", color=TEAL)
    ax1.set_xticks(x); ax1.set_xticklabels(metrics, fontweight="bold", fontsize=9.5)
    ax1.set_ylim(0, 114)
    ax1.set_title("PF Paradox Eliminated (MVA Util = 1.00)", fontweight="bold", color=MINT)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, fontsize=9)
    ax1.grid(axis="y", alpha=0.4)

    ekeys = ["nominal_4quad_cvar_mpc", "heatwave_plus12c_ambient", "carbon_surge_plus30pct", "bess_derated_50pct_soc", "bess_outage_load_tsc_only"]
    elbls = ["Nominal\n4-Quad", "+12°C\nHeatwave", "+30% CO2\nSurge", "50% SoC\nDerating", "BESS Out\n(Fallback)"]
    epf = [ext[k]["pf_violation_cut_pct"] for k in ekeys]
    epk = [ext[k]["peaks_prevented"] for k in ekeys]
    bars = ax2.bar(elbls, epf, color=[TEAL, RED, AMBER, VIOLET, BLUE], edgecolor=BG, width=0.58)
    for b, pf_v, pk_v in zip(bars, epf, epk):
        ax2.text(b.get_x() + b.get_width()/2, pf_v + 1.8, f"{pf_v:.1f}%\n({pk_v}/20)", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("PF < 90% Violation Reduction (%)")
    ax2.set_title("Extreme Grid Disaster Stress Suite", fontweight="bold", color=BLUE)
    ax2.grid(axis="y", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig11_ieee1547_extreme.png", facecolor=BG)
    plt.close(fig)


def fig_12_edge_latency_and_murphy():
    ed = json.loads(Path("results/edge_latency_benchmark.json").read_text(encoding="utf-8"))
    p5 = json.loads(Path("results/penta_paradigm_v5.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=220)
    fig.suptitle("Edge PLC/IPC Latency Benchmark & Penta-Paradigm v5 Murphy Dominance", fontsize=13.5, fontweight="bold", y=0.98)

    items = ["Tabular CPU\nP50", "Tabular CPU\nP95", "SSM Edge TS\nCPU P50", "SSM Edge TS\nCPU P95"]
    vals = [ed["tabular_cpu_latency_ms"]["p50_ms"], ed["tabular_cpu_latency_ms"]["p95_ms"],
            ed["ssm_cpu_latency_ms"]["p50_ms"], ed["ssm_cpu_latency_ms"]["p95_ms"]]
    if ed.get("ssm_gpu_latency_ms"):
        items.append("SSM GPU\nP95")
        vals.append(ed["ssm_gpu_latency_ms"]["p95_ms"])
    bars = ax1.bar(items, vals, color=[MINT, TEAL, BLUE, VIOLET, AMBER][:len(items)], edgecolor=BG, width=0.58)
    ax1.axhline(10.0, color=RED, ls="--", lw=1.6, label="10 ms Real-Time Budget")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width()/2, v + max(vals) * 0.03, f"{v:.2f} ms", ha="center", fontweight="bold", fontsize=9)
    ax1.set_ylim(0, max(max(vals) * 1.25, 11.5))
    ax1.set_ylabel("Single-Tick Latency (ms)")
    ax1.set_title(f"TorchScript Parity Err: {ed['torchscript_parity_max_abs_err']:.1e}", fontweight="bold", color=MINT)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, fontsize=8.8)
    ax1.grid(axis="y", alpha=0.4)

    mur = p5["murphy_dominance"]
    etas = [r["eta"] for r in mur]
    lc = [r["chronos_loss"] for r in mur]
    lr = [r["sudden_rise_loss"] for r in mur]
    ax2.plot(etas, lr, "o--", color=RED, lw=2.2, ms=6.5, label="Sudden-Rise Baseline")
    ax2.plot(etas, lc, "o-", color=TEAL, lw=2.5, ms=6.5, label="CHRONOS-STEEL v5 (OOF Platt)")
    ax2.fill_between(etas, lc, lr, where=np.array(lc) <= np.array(lr), color=TEAL, alpha=0.18)
    ax2.set_xlabel("Decision Cost Ratio η")
    ax2.set_ylabel("Elementary Loss S_η")
    ax2.set_title(f"Murphy Dominance: {p5['murphy_pass_count']}/{len(mur)} Thresholds", fontweight="bold", color=TEAL)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, fontsize=9)
    ax2.grid(alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig12_edge_murphy_v5.png", facecolor=BG)
    plt.close(fig)


def main():
    fig_09_hmm_and_causal_graph()
    fig_10_penta_ablation_and_crc()
    fig_11_ieee1547_4quad_and_extreme()
    fig_12_edge_latency_and_murphy()
    print(f"Generated 4 high-DPI v5 figures in {OUT}")


if __name__ == "__main__":
    main()
