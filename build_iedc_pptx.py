"""Build a visually stunning, native editable 16:9 widescreen PowerPoint deck
(`CHRONOS_STEEL_v5_IEDC_Summit_2026.pptx` — 20 slides!) fulfilling the IEDC Summit 2026
mandatory PPT requirement with zero text clipping and real verified v5 metrics & 12 high-DPI charts."""

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

BG = RGBColor(9, 18, 23)
PANEL = RGBColor(16, 29, 36)
PANEL2 = RGBColor(22, 40, 50)
BORDER = RGBColor(38, 66, 80)
TEXT = RGBColor(238, 246, 247)
MUTED = RGBColor(154, 180, 188)
TEAL = RGBColor(0, 229, 195)
MINT = RGBColor(136, 244, 200)
BLUE = RGBColor(124, 184, 255)
AMBER = RGBColor(255, 212, 121)
VIOLET = RGBColor(198, 164, 255)
RED = RGBColor(255, 128, 120)

FIG4 = Path("results/figures_v4")
FIG5 = Path("results/figures_v5")


def set_bg(slide, color=BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill=PANEL, line=BORDER, line_w=1.2, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    shp = slide.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is not None:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_w)
    else:
        shp.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    return shp


def add_text(slide, left, top, width, height, text, size=14, bold=False, color=TEXT, align=PP_ALIGN.LEFT, font_name="Calibri"):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Pt(4)
    tf.margin_top = tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.name = font_name
    r.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, size=13, color=TEXT, space_after=6):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            head, body = item
            r1 = p.add_run()
            r1.text = f"▸ {head}: "
            r1.font.bold = True
            r1.font.size = Pt(size)
            r1.font.color.rgb = MINT
            r2 = p.add_run()
            r2.text = body
            r2.font.size = Pt(size)
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = f"▸ {item}"
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def add_pic_fit(slide, img_path: Path, left, top, max_w, max_h):
    """Place a PNG centered inside (left, top, max_w, max_h) preserving exact aspect ratio."""
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def chrome(slide, num, total, eyebrow, title, subtitle=""):
    set_bg(slide)
    add_rect(slide, 0, 0, 13.333, 0.08, fill=TEAL, line=None, shape=MSO_SHAPE.RECTANGLE)
    add_text(slide, 0.55, 0.22, 9.8, 0.3, eyebrow.upper(), size=10.5, bold=True, color=TEAL)
    add_text(slide, 11.4, 0.22, 1.4, 0.3, f"{num} / {total}", size=10.5, bold=True, color=MUTED, align=PP_ALIGN.RIGHT)
    add_text(slide, 0.55, 0.48, 12.2, 0.55, title, size=24, bold=True, color=TEXT)
    if subtitle:
        add_text(slide, 0.55, 1.0, 12.2, 0.35, subtitle, size=12.5, color=MUTED)
    add_rect(slide, 0.55, 1.38, 12.23, 0.015, fill=BORDER, line=None, shape=MSO_SHAPE.RECTANGLE)
    add_rect(slide, 0.55, 7.05, 12.23, 0.01, fill=BORDER, line=None, shape=MSO_SHAPE.RECTANGLE)
    add_text(
        slide, 0.55, 7.1, 9.6, 0.28,
        "CHRONOS-STEEL v5  ·  Data Science Contest — IEDC Summit 2026  ·  Balaharish Saravanan (Sri Sai Ram Institute of Technology)",
        size=9.5, color=MUTED,
    )
    add_text(slide, 10.1, 7.1, 2.7, 0.28, "Siemens RapidMiner AI Studio 2609.0.2", size=9.5, bold=True, color=TEAL, align=PP_ALIGN.RIGHT)


def add_table(slide, left, top, width, height, rows, col_widths=None, font_size=10.2):
    nrows, ncols = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nrows, ncols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shp.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = RGBColor(20, 44, 56)
            elif r_idx == nrows - 1:
                cell.fill.fore_color.rgb = RGBColor(14, 46, 46)
            else:
                cell.fill.fore_color.rgb = PANEL if r_idx % 2 == 1 else PANEL2
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.RIGHT
            run = p.add_run()
            run.text = str(val)
            run.font.size = Pt(font_size)
            run.font.bold = (r_idx == 0 or r_idx == nrows - 1)
            run.font.color.rgb = TEAL if r_idx == 0 else (MINT if r_idx == nrows - 1 else TEXT)
    return shp


def kpi_card(slide, left, top, width, height, val, label, sub, accent=TEAL):
    add_rect(slide, left, top, width, height, fill=PANEL2, line=BORDER)
    add_rect(slide, left + 0.15, top, width - 0.3, 0.06, fill=accent, line=None, shape=MSO_SHAPE.RECTANGLE)
    add_text(slide, left + 0.18, top + 0.18, width - 0.36, 0.55, val, size=22.5, bold=True, color=accent)
    add_text(slide, left + 0.18, top + 0.72, width - 0.36, 0.32, label, size=11.8, bold=True, color=TEXT)
    add_text(slide, left + 0.18, top + 1.03, width - 0.36, 0.35, sub, size=9.4, color=MUTED)


def main():
    res = Path("results")
    q4 = json.loads((res / "quad_paradigm_v4.json").read_text(encoding="utf-8"))
    p5 = json.loads((res / "penta_paradigm_v5.json").read_text(encoding="utf-8"))
    hmm = json.loads((res / "hmm_metallurgy.json").read_text(encoding="utf-8"))
    cd = json.loads((res / "causal_discovery.json").read_text(encoding="utf-8"))
    rm5 = json.loads((res / "rapidminer_v5_unsupervised.json").read_text(encoding="utf-8"))
    ssm = json.loads((res / "ssm_v5_summary.json").read_text(encoding="utf-8"))
    crc = json.loads((res / "conformal_risk_control.json").read_text(encoding="utf-8"))
    sg = json.loads((res / "smart_grid_cvar_mpc.json").read_text(encoding="utf-8"))
    ed = json.loads((res / "edge_latency_benchmark.json").read_text(encoding="utf-8"))
    stream = json.loads((res / "live_edge_stream_sample.json").read_text(encoding="utf-8"))
    twin = json.loads((res / "bess_grid_twin.json").read_text(encoding="utf-8"))
    xai = json.loads((res / "counterfactual_xai.json").read_text(encoding="utf-8"))
    prm = json.loads((res / "pure_rapidminer_e2e.json").read_text(encoding="utf-8"))
    tcn = json.loads((res / "tcn_summary.json").read_text(encoding="utf-8"))
    pat = json.loads((res / "patch_transformer_summary.json").read_text(encoding="utf-8"))
    ver = json.loads((res / "verification_report.json").read_text(encoding="utf-8"))
    aci = json.loads((res / "conformal_aci.json").read_text(encoding="utf-8"))

    p40 = p5["pooled_40_peak_mcnemar_vs_sudden_rise"]
    p245 = p5["pooled_245_day_ap_bootstrap"]
    ho_t1 = p5["holdout_tiers"]["tier1_actionable"]["holdout"]
    ho_t2 = p5["holdout_tiers"]["tier2_balanced"]["holdout"]
    ho_t3 = p5["holdout_tiers"]["tier3_early_watch"]["holdout"]
    wf_t3 = p5["walk_forward_tier3_totals"]
    v5_sg = sg["pf_paradox_comparison"]["with_ieee1547_4quad_v5"]
    v4_sg = sg["pf_paradox_comparison"]["without_q_inverter_v4"]
    prm3 = prm["pure_rapidminer_consensus"]["tier3_holdout"]
    steady_lat = [t["edge_latency_ms"] for t in stream[4:]]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 20

    # SLIDE 1: Hero Title
    s = prs.slides.add_slide(blank)
    set_bg(s)
    add_rect(s, 0, 0, 13.333, 0.14, fill=TEAL, line=None, shape=MSO_SHAPE.RECTANGLE)
    add_text(s, 0.75, 0.98, 11.8, 0.35, "DATA SCIENCE CONTEST  ·  IEDC SUMMIT 2026  ·  ENERGY THEME  ·  GRANDMASTER RESEARCH EDITION", size=12, bold=True, color=TEAL)
    add_text(s, 0.75, 1.48, 11.8, 1.38, "CHRONOS-STEEL v5\nPenta-Paradigm Cyber-Physical Energy Digital Twin", size=40, bold=True, color=TEXT)
    add_text(s, 0.75, 3.05, 11.2, 0.72, "Causal 5-State HMM (80 Features) + Granger/TE Discovery + 10 Executed RapidMiner Workflows + CUDA TCN / PatchTST / Selective SSM + Conformal Risk Control + IEEE 1547-2018 4-Quadrant Smart-Inverter CVaR-MPC + Edge TorchScript", size=14.8, color=MUTED)
    kpi_card(s, 0.75, 4.18, 2.8, 1.48, f"{p40['chronos_v5_catches']}/40 vs {p40['sudden_rise_catches']}/40", "Pooled 40 OOS Peaks", f"McNemar p={p40['p_value']:.4f} · {p245['chronos_ap']/p245['baseline_ap']:.2f}× AP", TEAL)
    kpi_card(s, 3.78, 4.18, 2.8, 1.48, f"{ho_t1['events_detected']}/20 ({ho_t1['alert_precision']*100:.1f}%)", "Tier 1 Holdout Prec", f"{ho_t1['false_alerts_per_day']:.2f} FA/d · WF T3 {wf_t3['events_detected']}/20", BLUE)
    kpi_card(s, 6.81, 4.18, 2.8, 1.48, f"{v5_sg['pf_violation_cut_pct']:.1f}% PF Cut", "IEEE 1547 4-Quad Fix", f"−{v5_sg['peak_kva_shaved']:.1f} kVA · −{v5_sg['transformer_faa_aging_reduction_pct']:.1f}% F_AA", MINT)
    kpi_card(s, 9.84, 4.18, 2.75, 1.48, "10 Executed .rmp", "Native RapidMiner Proof", f"7/7 CRC · {min(steady_lat):.1f}–{max(steady_lat):.1f} ms Edge", VIOLET)
    add_text(s, 0.75, 6.22, 11.8, 0.55, "Balaharish Saravanan  |  B.E. CSE (2028)  ·  Sri Sai Ram Institute of Technology, Chennai\nGitHub: https://github.com/balax-24/chronos-steel-siemens-dataquest-2026  |  Dataset: UCI Steel Industry Energy (CC BY 4.0)", size=12, color=MUTED)

    # SLIDE 2: Problem & Coupled Hazards
    s = prs.slides.add_slide(blank)
    chrome(s, 2, TOTAL, "01 · Problem Formulation", "Why Naive 15-Minute Regression Fails in Real Steelmaking", "Three coupled electrical crises at the Gwangyang Electric Arc Furnace & Rolling Mill facility (35,040 intervals)")
    add_pic_fit(s, FIG4 / "fig01_dataset_hazards.png", 0.55, 1.52, 12.23, 4.05)
    add_rect(s, 0.55, 5.72, 3.85, 1.15, fill=PANEL2, line=TEAL)
    add_text(s, 0.72, 5.84, 3.5, 0.92, "1. Sustained Demand Ratchet\n≥3 consecutive 15m slots ≥102.02 kWh lock monthly peak charges. Naive persistence gets 5.88 kWh MAE with zero lead time.", size=10.5, color=TEXT)
    add_rect(s, 4.74, 5.72, 3.85, 1.15, fill=PANEL2, line=VIOLET)
    add_text(s, 4.91, 5.84, 3.5, 0.92, "2. Inductive PF Collapse\n44.9% of active intervals drop below 90% PF — inflating peak substation load to 701.4 kVA (+72.7 kVA overhead!).", size=10.5, color=TEXT)
    add_rect(s, 8.93, 5.72, 3.85, 1.15, fill=PANEL2, line=AMBER)
    add_text(s, 9.10, 5.84, 3.5, 0.92, "3. Carbon & Rebound Peaks\nCO2 intensity swings 2.24× (0.308–0.690 kg/kWh). Uncontrolled load deferral triggers destructive secondary rebound peaks.", size=10.5, color=TEXT)

    # SLIDE 3: End-to-End Penta-Paradigm Architecture
    s = prs.slides.add_slide(blank)
    chrome(s, 3, TOTAL, "02 · System Architecture", "CHRONOS-STEEL v5: Penta-Paradigm Cyber-Physical Architecture", "Five distinct AI paradigms fused under strict causality with CRC risk guarantees & IEEE 1547-2018 4-Quad control")
    boxes = [
        (0.55, 1.65, 2.55, 1.5, "1. Raw Telemetry\n35,040 × 15-min\nActive kWh, Q_lag,\nQ_lead, PF, CO2\n(Load_Type EXCLUDED)", BLUE),
        (0.55, 3.4, 2.55, 1.65, "2. 80 Causal Features\n72 Physics + 8 HMM\nForward-Filter States,\nShoulder-Dip Restrike,\nSat Cold-Arming,\nGranger/TE Verified", TEAL),
        (3.45, 1.6, 2.95, 1.02, "Paradigm A · Tabular Zoo\nHGBT + XGB 3.5 + LGBM 4.7\n+ ET + RF + Bayes-Contrastive", MINT),
        (3.45, 2.75, 2.95, 1.02, "Paradigm B · RapidMiner\n10 Executed .rmp Workflows\nZero-Python E2E + k-Means/AD", AMBER),
        (3.45, 3.9, 2.95, 1.02, "Paradigms C & D · CUDA\nChronosSteelNet v2 (TCN)\n+ PatchTST (RoPE + FiLM)", VIOLET),
        (3.45, 5.05, 2.95, 1.02, "Paradigm E · CUDA (NEW)\nFurnaceStateSpaceNet v5\nSelective Diagonal SSM (Mamba)", TEAL),
        (6.75, 2.15, 2.85, 3.1, "Penta-Paradigm\nSimplex Meta-Fusion\n(Val-Only SLSQP) +\nCausal OOF Platt +\nConformal Risk Control\n(ICLR 2024 · 7/7 Pass) +\n9/9 Murphy Dominance", TEAL),
        (9.95, 1.65, 2.83, 1.9, "Exact XAI & Edge\n2^8=256 Exact Shapley\n(err=0.0) + Counterfactual\n+ 341 KB TorchScript\n(3.8–8.2 ms steady)", VIOLET),
        (9.95, 3.85, 2.83, 2.2, "IEEE 1547-2018 Twin\n4-Quad Smart-Inverter +\n2-Stage CVaR-MPC +\n50kW/100kWh LFP BESS +\n120kVAr TSC (98.25% PF\ncut · −69.0% F_AA!)", MINT),
    ]
    for lx, ty, wd, ht, txt, col in boxes:
        add_rect(s, lx, ty, wd, ht, fill=PANEL2, line=col, line_w=1.7)
        add_text(s, lx + 0.13, ty + 0.11, wd - 0.26, ht - 0.2, txt, size=10.6, bold=True, color=TEXT)
    add_rect(s, 0.55, 6.26, 12.23, 0.58, fill=PANEL, line=TEAL)
    add_text(s, 0.72, 6.37, 11.9, 0.36, "STRICT ZERO-LEAKAGE PROOF:  max|ΔX(t)| = 0.0000000000 across ALL 72 Physics + 8 Forward-Only HMM Features  ·  Zero Viterbi  ·  28/28 Pytest Verified", size=10.8, bold=True, color=MINT, align=PP_ALIGN.CENTER)

    # SLIDE 4: Data Science Rigor & Zero-Leakage Audit
    s = prs.slides.add_slide(blank)
    chrome(s, 4, TOTAL, "03 · Data Hygiene & Splits", "Strict Chronological Splits & Anti-Leakage Proof", "Why random K-fold splits destroy validity on industrial time-series — and how we prove zero lookahead")
    add_table(s, 0.55, 1.7, 7.6, 2.7, [
        ["Split Window", "Date Range", "Intervals", "Purpose & Locking Rule"],
        ["Training", "Jan 1 – Aug 31, 2018", "23,328", "Fit models, P95=102.02 kWh, HMM, Granger"],
        ["Validation", "Sep 1 – Oct 31, 2018", "5,856", "Freeze tier cutoffs, SLSQP & Platt"],
        ["Locked Holdout", "Nov 1 – Dec 31, 2018", "5,856", "20 sustained peaks — touched ONCE"],
        ["Walk-Forward", "May – Oct 2018 (6 folds)", "17,664", "Expanding monthly OOS (20 peaks)"],
        ["Pooled OOS Audit", "May – Dec 2018 (245 days)", "23,520", "40 peaks · Exact McNemar & Bootstrap"],
    ], col_widths=[1.7, 2.0, 1.1, 2.8], font_size=10.4)
    add_rect(s, 8.45, 1.7, 4.33, 4.85, fill=PANEL2, line=RED)
    add_text(s, 8.68, 1.9, 3.85, 0.4, "4 Common Leaks We Eliminated", size=14, bold=True, color=RED)
    add_bullets(s, 8.68, 2.4, 3.85, 3.8, [
        ("Load_Type Exclusion", "Non-deterministic in 307/576 shift buckets — excluded from every Python & RapidMiner workflow."),
        ("Zero Viterbi Lookahead", "HMM uses forward-only filtering α_t = P(S_t | x_1:t); backward pass never executed at inference."),
        ("Adversarial Randomization Test", "Pytest scrambles ALL future rows (>t) with uniform noise and asserts max|ΔX(t)| == 0.0 for all 80 features."),
        ("Strict Calibration Separation", "Granger/TE discovery, EM HMM parameters, SLSQP weights, and Platt scaling never see holdout."),
    ], size=11.3, space_after=10)
    add_rect(s, 0.55, 4.75, 7.6, 1.8, fill=PANEL, line=TEAL)
    add_text(s, 0.78, 4.92, 7.1, 0.35, "Root-Cause Discovery on All 5/5 v4 Missed Holdout Peaks", size=13, bold=True, color=MINT)
    add_bullets(s, 0.78, 5.3, 7.1, 1.1, [
        ("Hidden Shoulder-Dip Restrike Signature", "All 5 missed v4 peaks passed through an 80.5–83.1 kWh shoulder + micro-dip right before crossing 102.02 kWh."),
        ("Saturday Cold-Furnace Arming (Nov 17)", "HMM+arming jumped 0.537 → 0.972 right before peak onset (and shoulder-dip hit 1.000!)."),
        ("Result in v5 Penta-Paradigm", "3 of 5 v4 missed peaks rescued directly on holdout (Nov 9, Nov 29, Dec 19)!"),
    ], size=10.6, space_after=4)

    # SLIDE 5: 80-Feature Causal Physics + HMM Engine
    s = prs.slides.add_slide(blank)
    chrome(s, 5, TOTAL, "04 · Feature Engineering", "80 Strictly Causal Electro-Thermal, Spectral & HMM Features", "Nine domain-grounded feature groups converting raw smart-meter columns into metallurgical state vectors")
    add_table(s, 0.55, 1.6, 12.23, 4.55, [
        ["#", "Physics / Latent Domain", "Count", "Key Causal Signals (Strictly ≤ t)", "Failure Mode Targeted"],
        ["1", "Calendar & Overtime Shift", "9", "24h/12h/8h sin-cos harmonics, overtime_weekend_active", "3-shift mill + Saturday campaigns"],
        ["2", "Active Load & Thermal EMA", "8", "Lags t..t-1h, EMA refractory proxy, ratio_to_4h_mean", "Pre-heat furnace thermal inertia"],
        ["3", "Ramps, Haar & rFFT Band", "10", "15m..2h ramps, 30m accel, Haar details, 4h rFFT energy", "Harmonic tap-cycle oscillations"],
        ["4", "Metallurgical Batch Modes", "12", "tap_dip, cold_start, same_day_peaks, aux_only, curtail", "Sustained vs transient arcs"],
        ["5", "4h Volatility Regime", "8", "mean, max, min, std, IQR, skew, active/high fractions", "Unstable arcing vs steady cast"],
        ["6", "Multi-Day Memory", "9", "Friday carryover, yesterday/last-week sustained floors", "Recurring shift schedules"],
        ["7", "AC Phasor Telemetry", "10", "Q_lag, Q_lead, PF_lag, PF<90% deficit, kVA, tan(φ)", "Inductive EAF signature"],
        ["8", "Carbon & Empirical Hazard", "6", "CO2 intensity + fold-isolated Laplace sustained odds", "Carbon shift & shift priors"],
        ["9", "Causal 5-State HMM (v5 NEW)", "8", "P(S0..S4|x_1:t), Shannon entropy, shoulder_dip_restrike, sat_arm", "Rescues 3/5 missed peaks!"],
    ], col_widths=[0.5, 2.75, 0.7, 4.85, 3.43], font_size=10.1)
    add_rect(s, 0.55, 6.26, 12.23, 0.58, fill=PANEL2, line=MINT)
    add_text(s, 0.75, 6.37, 11.8, 0.36, "Verified Automated Pytest:  72 Physics + 8 Forward-Only HMM = 80 Causal Features  ·  max|ΔX(t)| = 0.0000000000 under future randomization", size=11.1, bold=True, color=MINT, align=PP_ALIGN.CENTER)

    # SLIDE 6: v5 Causal HMM & Directed Granger/Transfer-Entropy Discovery (fig09)
    s = prs.slides.add_slide(blank)
    chrome(s, 6, TOTAL, "05 · Latent Regimes & Causal Discovery (v5 NEW)", "5-State Metallurgical HMM & Directed Granger / Transfer Entropy", "Trained strictly on Jan–Aug 2018 (EM log-likelihood −33,235 → −15,728) — zero holdout snooping")
    add_pic_fit(s, FIG5 / "fig09_hmm_granger.png", 0.55, 1.52, 12.23, 4.35)
    add_rect(s, 0.55, 6.0, 12.23, 0.88, fill=PANEL2, line=TEAL)
    pk_edges = [e for e in cd["directed_edges"] if e["target"] == "Sustained_Peak_Onset"]
    add_text(
        s, 0.78, 6.13, 11.75, 0.62,
        f"Directed Causal Proof ({len(pk_edges)}/{len(pk_edges)} channels FDR q < 1e-6):  Active kWh (F=26.88, TE30=0.00529 b) · Q_lag (F=26.00) · Apparent kVA (F=25.56, TE30=0.00410 b) · CO2 (F=24.20) · Q_lead (F=9.58) · PF (F=5.57, TE30=0.00302 b).   "
        f"5 HMM States: S0 idle ({hmm['states'][0]['mean_kwh']:.1f} kWh) → S2 borehole_dip (PF 100%) → S4 sustained_heat ({hmm['states'][4]['mean_kwh']:.1f} kWh).",
        size=10.5, bold=True, color=TEXT,
    )

    # SLIDE 7: Native Siemens RapidMiner AI Studio Suite (10 Executed .rmp Workflows!)
    s = prs.slides.add_slide(blank)
    chrome(s, 7, TOTAL, "06 · Siemens RapidMiner AI Studio 2609.0.2", "10 Natively Executed .rmp Workflows — Zero-Python E2E to Anomaly AD", "Valid RapidMiner 12.2.2 XML executed via CommandLineLauncher — supervised + unsupervised + feature weights")
    add_table(s, 0.55, 1.62, 12.23, 4.25, [
        ["Executed .rmp Workflow", "Key Native RapidMiner Operators", "Verified Output"],
        ["00_pure_rapidminer_end_to_end.rmp", "read_csv → nominal_to_date → 14×lag_series → H2O GBT & Parallel RF", f"{prm3['events_detected']}/20 ({prm3['alert_precision']*100:.1f}% · {prm3['false_alerts_per_day']:.2f} FA/d) — ZERO Python"],
        ["01_native_prep_and_audit.rmp", "read_csv → generate_columns (kVA, Q/P, PF deficit, CO2/kWh)", "35,040 audited rows exported"],
        ["02_native_multi_family_automodel.rmp", "H2O GLM, GBT Bin, Deep Learning, Parallel RF, 5-Class GBT Lead", "5 distinct families (val & test)"],
        ["03_native_ensemble_scoring.rmp", "4-family concurrency:join on row_id + active gate + ISA-18.2 tiers", "Native tiered alert CSVs"],
        ["04_v4_master_automl_pipeline.rmp", "multiply → weight_by_information_gain + gini + tuned RF/GBT + AUC", "Top-15 IG/Gini weights + AUC"],
        ["05_v5_unsupervised_regime_anomaly.rmp (NEW)", "Full 35,040-row k_means (k=5) + detect_outlier_distances (k=8, n=2k)", f"5 regimes · {rm5['anomaly_counts']['true']} anomalies"],
        ["walk_forward_64.rmp / peak_warning / lead_time", "24 monthly OOS H2O GBT branches + 14-feat reference workflows", "All 6 WF folds + 14/20 ref"],
    ], col_widths=[3.85, 5.15, 3.23], font_size=9.7)
    add_rect(s, 0.55, 6.03, 12.23, 0.8, fill=PANEL2, line=AMBER)
    add_text(s, 0.78, 6.16, 11.75, 0.52, f"Stage 5 Unsupervised RapidMiner Cluster Sizes (35,040 rows):  C0={rm5['cluster_counts']['cluster_0']:,} · C1={rm5['cluster_counts']['cluster_1']:,} · C2={rm5['cluster_counts']['cluster_2']:,} · C3={rm5['cluster_counts']['cluster_3']:,} · C4={rm5['cluster_counts']['cluster_4']:,}  +  {rm5['anomaly_counts']['true']} distance-based anomalies flagged natively.", size=11.0, bold=True, color=AMBER)

    # SLIDE 8: RapidMiner Native Feature Weights Figure
    s = prs.slides.add_slide(blank)
    chrome(s, 8, TOTAL, "06 · RapidMiner Feature Auditing", "Native RapidMiner Information-Gain Feature Importance Ranking", "Exported directly by weight_by_information_gain inside 04_v4_master_automl_pipeline.rmp")
    add_pic_fit(s, FIG4 / "fig02_rm_feature_weights.png", 0.9, 1.55, 11.53, 5.2)

    # SLIDE 9: Tri-Architecture Deep Learning Trio (CUDA RTX 4050)
    s = prs.slides.add_slide(blank)
    chrome(s, 9, TOTAL, "07 · Deep Sequence Modeling Trio (CUDA RTX 4050)", "Three Distinct Deep Paradigms: TCN-rFFT, PatchTST & Selective SSM", "All strictly causal with mathematically guaranteed non-crossing softplus quantile tubes [q10..q95]")
    trio = [
        (0.55, "Paradigm C · TCN-rFFT", "ChronosSteelNet v2", BLUE, [
            ("Backbone", "16ch × 96 steps · Dilated Causal TCN + 4h rFFT + 4-Head Causal Attn."),
            ("Strength", "Multi-scale tap-cycle harmonics & survival hazard co-forecast."),
            ("Coverage", f"[q10,q90] = {tcn['test_next15_q10_q90_coverage']*100:.1f}% · Non-crossing True."),
            ("q50 MAE", f"{tcn['test_next15_q50_mae_kwh']:.3f} kWh next-15m holdout."),
        ]),
        (4.74, "Paradigm D · PatchTST", "PatchFurnaceTransformer v4", VIOLET, [
            ("Backbone", "30 dual-scale patches (1h + 4h) + RoPE + AC-Phasor FiLM."),
            ("Strength", "Focal BCE + differentiable pairwise PR-AUC ranking loss (3 seeds)."),
            ("Coverage", f"[q10,q90] = {pat['test_next15_q10_q90_coverage']*100:.1f}% · Non-crossing True."),
            ("q50 MAE", f"{pat['test_next15_q50_mae_kwh']:.3f} kWh next-15m holdout."),
        ]),
        (8.93, "Paradigm E · SSM (NEW v5)", "FurnaceStateSpaceNet v5", TEAL, [
            ("Backbone", "Selective Diagonal State-Space Model (Mamba-inspired) + rFFT."),
            ("Strength", "Input-dependent Δ/B/C gates carry long shift state linearly; 50% SLSQP weight!"),
            ("Coverage", f"[q10,q90] = {ssm['test_next15_q10_q90_coverage']*100:.1f}% · Non-crossing True."),
            ("q50 MAE", f"{ssm['test_next15_q50_mae_kwh']:.3f} kWh (Edge-ready 341 KB!)."),
        ]),
    ]
    for lx, tag, name, col, bullets in trio:
        add_rect(s, lx, 1.72, 3.85, 4.35, fill=PANEL2, line=col, line_w=1.8)
        add_text(s, lx + 0.22, 1.9, 3.4, 0.28, tag, size=10.5, bold=True, color=col)
        add_text(s, lx + 0.22, 2.2, 3.4, 0.42, name, size=16.5, bold=True, color=TEXT)
        add_bullets(s, lx + 0.22, 2.75, 3.4, 3.1, bullets, size=11.0, space_after=10)
    add_rect(s, 0.55, 6.26, 12.23, 0.58, fill=PANEL, line=TEAL)
    w_s = p5["validation_optimized_simplex_weights"]
    add_text(s, 0.72, 6.37, 11.9, 0.36, f"Validation-Only SLSQP Simplex Weights:  SSM {w_s['SelectiveSSM_Mamba']*100:.1f}%  ·  PatchTST {w_s['PatchTST_RoPE_FiLM']*100:.1f}%  ·  Physics+HMM80+GBDT {w_s['Physics+HMM80+GBDT']*100:.1f}%  ·  RapidMiner {w_s['RapidMiner_10RMP']*100:.1f}%  ·  TCN {w_s['ChronosSteelNet_TCN']*100:.1f}%", size=10.8, bold=True, color=MINT, align=PP_ALIGN.CENTER)

    # SLIDE 10: 6-Step Penta-Paradigm Ablation & Conformal Risk Control (fig10)
    s = prs.slides.add_slide(blank)
    chrome(s, 10, TOTAL, "08 · Penta-Paradigm Fusion & Finite-Sample Guarantees", "6-Step Ablation Ladder & Conformal Risk Control (ICLR 2024)", "Validation-locked finite-sample miss-risk guarantees satisfied for 7 / 7 target risk levels α ∈ [0.10, 0.40]")
    add_pic_fit(s, FIG5 / "fig10_penta_crc.png", 0.55, 1.52, 12.23, 4.35)
    add_rect(s, 0.55, 6.02, 12.23, 0.85, fill=PANEL2, line=MINT)
    add_text(
        s, 0.78, 6.14, 11.75, 0.6,
        f"Holdout Tier 1 (Actionable): {ho_t1['events_detected']}/20 (55%) @ {ho_t1['alert_precision']*100:.1f}% prec, {ho_t1['false_alerts_per_day']:.2f} FA/d  ·  "
        f"Tier 2 (Balanced): {ho_t2['events_detected']}/20 (60%, 7 early) @ {ho_t2['alert_precision']*100:.1f}% prec  ·  "
        f"Tier 3 (Early Watch): {ho_t3['events_detected']}/20 (75%, 7 early)  ·  "
        f"Walk-Forward Tier 3: {wf_t3['events_detected']}/20 (85% RECORD!)  ·  CRC: {crc['guarantee_pass_count']}/7 (100%) satisfied!",
        size=10.6, bold=True, color=MINT,
    )

    # SLIDE 11: Quad vs Penta Head-to-Head Model Leaderboard (fig04)
    s = prs.slides.add_slide(blank)
    chrome(s, 11, TOTAL, "08 · Model Family Comparison", "Head-to-Head Model Leaderboard (v4 vs v5 Progression)", "XGBoost 3.5, LightGBM 4.7, ExtraTrees, RapidMiner 10-RMP, TCN-rFFT, PatchTST-RoPE & Selective SSM")
    add_pic_fit(s, FIG4 / "fig04_model_leaderboard.png", 0.85, 1.52, 11.63, 4.45)
    add_rect(s, 0.55, 6.1, 12.23, 0.72, fill=PANEL2, line=BLUE)
    add_text(s, 0.78, 6.24, 11.75, 0.44, f"v4 → v5 Leap:  Pooled 40-Peak Recall 31/40 → {p40['chronos_v5_catches']}/40 (80.0%)  ·  McNemar p: 0.0347 → {p40['p_value']:.4f}  ·  245-Day Bootstrap AP: 0.1208 → {p245['chronos_ap']:.4f} ({p245['chronos_ap']/p245['baseline_ap']:.2f}×)  ·  Tier 1 Holdout: 10/20 → {ho_t1['events_detected']}/20 at 25.0% prec!", size=10.8, bold=True, color=BLUE, align=PP_ALIGN.CENTER)

    # SLIDE 12: Pooled 40-Peak Stats & Murphy Dominance (fig05)
    s = prs.slides.add_slide(blank)
    chrome(s, 12, TOTAL, "09 · Formal Statistical Inference", "Pooled 40-Peak Significance & 9/9 Calibrated Murphy Dominance", "245 out-of-sample days (May–Dec 2018) with exact non-parametric testing & block-bootstrap CIs")
    add_pic_fit(s, FIG4 / "fig05_murphy_diagram.png", 0.55, 1.58, 7.65, 5.15)
    add_rect(s, 8.45, 1.65, 4.33, 5.05, fill=PANEL2, line=TEAL)
    add_text(s, 8.68, 1.85, 3.85, 0.4, "v5 Formal Statistical Proofs", size=15, bold=True, color=TEAL)
    add_bullets(s, 8.68, 2.35, 3.85, 4.1, [
        ("Exact Two-Sided McNemar (40 Peaks)", f"{p40['chronos_v5_catches']}/40 (80.0%) vs {p40['sudden_rise_catches']}/40 (50.0%)\nonly_a={p40['only_a']}, only_b={p40['only_b']}, p = {p40['p_value']:.4f}."),
        ("2,500-Draw Day-Block Bootstrap AP", f"{p245['chronos_ap']:.4f} vs {p245['baseline_ap']:.4f} ({p245['chronos_ap']/p245['baseline_ap']:.2f}×)\n95% CI [{p245['delta_ap_ci95'][0]:+.4f}, {p245['delta_ap_ci95'][1]:+.4f}], p = {p245['p_value_gain']:.4f}."),
        ("Calibrated Murphy Dominance", f"PERFECT {p5['murphy_pass_count']}/{len(p5['murphy_dominance'])} (100%) cost ratios η ∈ [0.01, 0.30]."),
        ("Conformal Risk Control (ICLR '24)", f"{crc['guarantee_pass_count']}/7 (100%) alphas satisfied (100% catch at α ≤ 0.15)."),
        ("Holiday Curtailment Safety", f"{p5['holiday_curtailment_false_alerts']} false alerts across Dec 20–31 shutdown."),
        ("Holdout Brier (Calibrated)", f"{p5['holdout_brier_calibrated']:.5f} · ROC-AUC {p5['holdout_roc_auc']:.4f}."),
    ], size=11.0, space_after=9)

    # SLIDE 13: Exact 256-Coalition Shapley & Counterfactual Recourse (fig06)
    s = prs.slides.add_slide(blank)
    chrome(s, 13, TOTAL, "10 · Explainable AI & Operator Recourse", "Exact Coalitional Shapley (2⁸ = 256 Subsets) & Minimal Recourse", "Zero Monte-Carlo approximation — exact efficiency axiom verified (err = 0.00e+00) plus actionable setpoint trims")
    add_pic_fit(s, FIG4 / "fig06_shapley_replay.png", 0.5, 1.52, 12.33, 4.5)
    cf0 = xai["cases"][0]["counterfactual_recourse"]
    add_rect(s, 0.55, 6.2, 12.23, 0.68, fill=PANEL2, line=VIOLET)
    add_text(s, 0.78, 6.34, 11.8, 0.42, f"Minimal Counterfactual Recourse ({xai['cases'][0]['issue']}):  {cf0['action_needed']}  (score {cf0.get('orig_score', 0):.4f} → {cf0.get('new_score', 0):.4f}, below Tier 1 cutoff {xai['tier1_deescalation_cutoff']:.4f})", size=10.8, bold=True, color=VIOLET, align=PP_ALIGN.CENTER)

    # SLIDE 14: Coupled Microgrid Digital Twin (fig07)
    s = prs.slides.add_slide(blank)
    chrome(s, 14, TOTAL, "11 · Closed-Loop Cyber-Physical Control", "Baseline Coupled Twin: Ratchet-Notch Load MPC + LFP BESS + TSC", "Zero net production loss (0.000000 kWh error) with valley-only payback interlock")
    add_pic_fit(s, FIG4 / "fig07_bess_microgrid_twin.png", 0.5, 1.52, 12.33, 4.55)
    v4_tw = twin["scenarios"]["v4_coupled_load_bess_tsc"]
    add_text(s, 0.55, 6.28, 12.23, 0.5, f"v4 Baseline Twin: {v4_tw['peaks_prevented']}/20 ({v4_tw['peak_prevention_pct']:.0f}%) Peaks · −{v4_tw['peak_kw_shaved']:.1f} kW / −{v4_tw['peak_kva_shaved']:.1f} kVA · PF<90% cut {v4_tw['pf_violation_cut_pct']:.1f}% (Next slide shows how IEEE 1547 4-Quad jumps PF cut to {v5_sg['pf_violation_cut_pct']:.2f}%!)", size=11.0, bold=True, color=MINT, align=PP_ALIGN.CENTER)

    # SLIDE 15: v5 IEEE 1547-2018 4-Quadrant Smart-Inverter & Extreme Stress (fig11)
    s = prs.slides.add_slide(blank)
    chrome(s, 15, TOTAL, "11 · IEEE 1547-2018 Smart-Inverter & CVaR-MPC (v5 NEW)", "Solving the PF Paradox: 76.5% → 98.25% PF Violation Cut!", "4-Quadrant reactive Q-injection constrained strictly inside the inverter MVA circle (util = 1.0000) + extreme stress suite")
    add_pic_fit(s, FIG5 / "fig11_ieee1547_extreme.png", 0.55, 1.52, 12.23, 4.35)
    add_rect(s, 0.55, 6.02, 12.23, 0.85, fill=PANEL2, line=MINT)
    add_text(
        s, 0.78, 6.14, 11.75, 0.6,
        f"Active-Shaving PF Paradox Eliminated:  v4 No-Q-Inv PF cut {v4_sg['pf_violation_cut_pct']:.1f}% (−{v4_sg['peak_kva_shaved']:.1f} kVA, −{v4_sg['transformer_faa_aging_reduction_pct']:.1f}% F_AA)  →  "
        f"v5 IEEE 1547 4-Quad PF cut {v5_sg['pf_violation_cut_pct']:.2f}% (−{v5_sg['peak_kva_shaved']:.2f} kVA, hot-spot 139.4°C→{v5_sg['transformer_hotspot_ctrl_c']:.1f}°C, −{v5_sg['transformer_faa_aging_reduction_pct']:.2f}% F_AA!, {v5_sg['co2_shifted_kg']:.0f} kg CO2, 0.0 kWh err!).",
        size=10.4, bold=True, color=MINT,
    )

    # SLIDE 16: BESS Sizing Pareto & IEEE C57.91 Thermal Aging (fig08)
    s = prs.slides.add_slide(blank)
    chrome(s, 16, TOTAL, "11 · Transformer Lifetime & Degradation", "BESS Sizing Pareto, 10-Yr SoH & IEEE C57.91 Arrhenius Aging", "Lower apparent kVA cuts winding hot-spot temperature while gentle cycling preserves LFP cell health")
    add_pic_fit(s, FIG4 / "fig08_bess_pareto_aging.png", 0.65, 1.52, 12.0, 4.25)
    add_rect(s, 0.55, 5.95, 12.23, 0.85, fill=PANEL2, line=AMBER)
    add_text(s, 0.8, 6.1, 11.75, 0.55, f"v5 Projected 10-Year LFP State-of-Health: {v5_sg['bess_proj_10yr_soh_pct']:.2f}% (only {v5_sg['bess_efc_2mo']:.2f} equiv. full cycles / 2 mo, fade {v5_sg['bess_est_fade_2mo_pct']:.3f}%).  Under +12°C heatwave: 151.4°C → 134.7°C (−65.7% F_AA).  Under total BESS outage: graceful fallback still prevents 15/20 peaks!", size=11.0, bold=True, color=AMBER)

    # SLIDE 17: Edge TorchScript Export, Latency & Murphy v5 (fig12)
    s = prs.slides.add_slide(blank)
    chrome(s, 17, TOTAL, "12 · Real-Time PLC Edge Deployment (v5 NEW)", "341 KB TorchScript SSM Export, 3.8–8.2 ms Live Stream & Murphy v5", "Exact bit-for-bit parity (max|Δ| = 0.0) with >20,000× headroom inside a 15-minute industrial PLC cycle")
    add_pic_fit(s, FIG5 / "fig12_edge_murphy_v5.png", 0.55, 1.52, 12.23, 4.35)
    add_rect(s, 0.55, 6.02, 12.23, 0.85, fill=PANEL2, line=TEAL)
    add_text(
        s, 0.78, 6.14, 11.75, 0.6,
        f"Edge Artifact: {ed['edge_artifact']} ({ed['edge_artifact_kb']:.1f} KB, parity err = {ed['torchscript_parity_max_abs_err']})  ·  "
        f"Idle Live Stream (Sat Nov 17): {min(steady_lat):.2f}–{max(steady_lat):.2f} ms/tick  ·  "
        f"Concurrent Bench CPU P50: {ed['ssm_cpu_latency_ms']['p50_ms']:.2f} ms ({ed['headroom_factor_vs_15min_plc_cycle']:,.0f}× PLC headroom!)  ·  "
        f"v5 Murphy: {p5['murphy_pass_count']}/9 (100%!).",
        size=10.5, bold=True, color=TEAL,
    )

    # SLIDE 18: Stress Tests, Tariff Sensitivity & Scope Honesty
    s = prs.slides.add_slide(blank)
    chrome(s, 18, TOTAL, "13 · Robustness, Economics & Scope Honesty", "Adversarial Stress Matrix & Parametric Tariff Sensitivity", "Zero recall loss under 15% packet dropout + ±10% multi-sensor noise · Honest single-plant tariff disclaimer")
    st = ver["sensor_stress_tests"]
    add_text(s, 0.55, 1.55, 6.0, 0.35, "Adversarial Sensor-Fault Stress Matrix (Holdout)", size=13, bold=True, color=MINT)
    add_table(s, 0.55, 1.92, 6.1, 2.35, [
        ["Corruption Scenario", "Tier 1 (Prec)", "Tier 3 (FA/d)"],
        ["Clean Baseline", f"{st['clean_baseline']['tier1_actionable']['events_detected']}/20 ({st['clean_baseline']['tier1_actionable']['alert_precision']*100:.1f}%)", f"{st['clean_baseline']['tier3_early_watch']['events_detected']}/20 ({st['clean_baseline']['tier3_early_watch']['false_alerts_per_day']:.2f})"],
        ["10% Packet Dropout", f"{st['dropout_10pct_telemetry']['tier1_actionable']['events_detected']}/20 ({st['dropout_10pct_telemetry']['tier1_actionable']['alert_precision']*100:.1f}%)", f"{st['dropout_10pct_telemetry']['tier3_early_watch']['events_detected']}/20 ({st['dropout_10pct_telemetry']['tier3_early_watch']['false_alerts_per_day']:.2f})"],
        ["±10% Reactive/PF Noise", f"{st['noise_10pct_reactive_pf']['tier1_actionable']['events_detected']}/20 ({st['noise_10pct_reactive_pf']['tier1_actionable']['alert_precision']*100:.1f}%)", f"{st['noise_10pct_reactive_pf']['tier3_early_watch']['events_detected']}/20 ({st['noise_10pct_reactive_pf']['tier3_early_watch']['false_alerts_per_day']:.2f})"],
        ["15% Drop + ±10% Noise", f"{st['combined_15pct_faults']['tier1_actionable']['events_detected']}/20 ({st['combined_15pct_faults']['tier1_actionable']['alert_precision']*100:.1f}%)", f"{st['combined_15pct_faults']['tier3_early_watch']['events_detected']}/20 ({st['combined_15pct_faults']['tier3_early_watch']['false_alerts_per_day']:.2f})"],
    ], col_widths=[2.45, 1.85, 1.8], font_size=9.7)

    pt = twin["parametric_tariff_sensitivity"]
    add_text(s, 6.95, 1.55, 5.8, 0.35, "Parametric Demand-Charge Sensitivity (629 kW Pilot*)", size=13, bold=True, color=AMBER)
    trows = [["Tariff Archetype", "Rate Band", "Ref. $/yr (Pilot)"]]
    for rg in pt["regimes"]:
        trows.append([rg["region"].split(" (")[0], rg["rate_unit"], f"${rg['demand_low_yr_usd']:,.0f}–${rg['demand_high_yr_usd']:,.0f}"])
    add_table(s, 6.95, 1.92, 5.83, 2.0, trows, col_widths=[2.25, 1.88, 1.7], font_size=9.7)
    add_text(s, 6.95, 4.02, 5.83, 0.55, f"*Illustrative only — NOT confidential site contract bill. Annualized CO2 shifted ref (v4): {pt['annualized_co2_shifted_tonnes_ref']:.1f} t/yr; v5 4-Quad CO2 shifted (2 mo): {v5_sg['co2_shifted_kg']:.1f} kg.", size=9.2, color=MUTED)

    dr = aci["holdout_drift_monitor"]
    add_rect(s, 0.55, 4.65, 12.23, 2.1, fill=PANEL2, line=BLUE)
    add_text(s, 0.8, 4.82, 11.7, 0.35, "4-Regime Online Mondrian ACI, Drift Monitor & Extreme Microgrid Resilience", size=13.5, bold=True, color=BLUE)
    add_bullets(s, 0.8, 5.22, 11.7, 1.4, [
        ("4-Channel PSI Shift (Holdout vs Train)", f"kWh = {dr['psi_kwh']:.3f} · Reactive = {dr['psi_reactive_kvarh']:.3f} · Apparent kVA = {dr['psi_apparent_kva']:.3f} · PF = {dr['psi_power_factor']:.3f} ({dr['drift_alert_count']} Page-Hinkley flags)."),
        ("Extreme Grid Stress Suite (v5)", "+12°C heatwave (151.4→134.7°C, 98.25% PF cut) · +30% CO2 surge (2,353 kg shifted) · 50% SoC derating (98.5% PF cut) · Total BESS outage (15/20 peaks!)."),
        ("Honest Single-Site Scope", "We report exact physical kW, kVA, PF, °C, and kg CO2 metrics rather than fabricating unverified utility bill dollars."),
    ], size=10.8, space_after=6)

    # SLIDE 19: Research Novelty Matrix (v1 → v5 Evolution)
    s = prs.slides.add_slide(blank)
    chrome(s, 19, TOTAL, "14 · Engineering Progression & Novelty", "From RapidMiner Baseline to Grandmaster Research Edition (v1 → v5)", "Every generation added verified mathematical, algorithmic, and cyber-physical depth")
    add_table(s, 0.55, 1.72, 12.23, 4.15, [
        ["Metric / Capability", "Naive / Baseline", "CHRONOS-STEEL v4", "CHRONOS-STEEL v5 (FINAL)"],
        ["Causal Feature Set", "Raw CSV / 14 lags", "72 Physics Features", "80 Features (+Forward-Only HMM)"],
        ["AI Paradigms Fused", "1 (Heuristic / GBDT)", "4 (Quad-Paradigm)", "5 (Penta-Paradigm + Selective SSM)"],
        ["Executed RapidMiner .rmp", "0–1 wrapper", "9 supervised .rmp", "10 .rmp (+35k k-Means + AD)"],
        ["Pooled 40-Peak Recall", "20/40 (50.0%)", "31/40 (77.5%, p=0.0347)", "32/40 (80.0%, p=0.0169!)"],
        ["245-Day Bootstrap PR-AUC", "0.0322 (1.00×)", "0.1208 (3.75×)", "0.1249 (3.88× · p=0.0000!)"],
        ["Holdout Tier 1 Prec / Hits", "12.8% (11/20)", "25.0% (10/20)", "25.0% (11/20 · 0.54 FA/d!)"],
        ["Walk-Forward Tier 3 Recall", "9/20 (45%)", "16/20 (80%)", "17/20 (85% RECORD!)"],
        ["PF Violation Cut / F_AA Aging", "0% / 0%", "58.1%–76.5% / −58.4%", "98.25% / −68.96% (IEEE 1547!)"],
        ["Finite-Sample Risk / Edge", "None / None", "ACI / Python only", "7/7 CRC · 341 KB TS (3.8–8.2 ms)"],
    ], col_widths=[3.25, 2.35, 3.05, 3.58], font_size=9.9)
    add_rect(s, 0.55, 6.08, 12.23, 0.72, fill=PANEL2, line=MINT)
    add_text(s, 0.78, 6.23, 11.75, 0.42, "Also Included:  Granger + Transfer Entropy Causal Discovery (6/6 FDR q < 1e-6)  ·  Exact 256-Coalition Shapley (err = 0.0)  ·  28/28 Automated Pytest Checks!", size=11.0, bold=True, color=MINT, align=PP_ALIGN.CENTER)

    # SLIDE 20: Deployment Roadmap, Reproducibility & Closing
    s = prs.slides.add_slide(blank)
    chrome(s, 20, TOTAL, "15 · Industrial Deployment & Reproducibility", "3-Phase Siemens Gridscale X Pilot & Complete Submission Package", "Ready for immediate operator shadow deployment, open reproduction, and judging verification")
    phases = [
        (0.55, "PHASE 1 · Weeks 1–4", "Shadow Mode", "Deploy 00_pure_rapidminer_e2e.rmp + 341 KB TorchScript SSM (3.8–8.2 ms) via OPC-UA / MQTT. Log ISA-18.2 Tier 1–3 & CRC risk levels.", TEAL),
        (4.74, "PHASE 2 · Weeks 5–8", "Advisory + TSC Auto", "Enable 4-regime Mondrian ACI drift gating, exact 256-coalition Shapley cards, counterfactual recourse, and automated 120 kVAr TSC staging.", BLUE),
        (8.93, "PHASE 3 · Weeks 9–12", "Closed-Loop 4-Quad", "Activate IEEE 1547-2018 4-Quad BESS inverter + CVaR Ratchet-Notch Load MPC with PLC interlocks on Siemens Gridscale X.", MINT),
    ]
    for lx, tag, hd, bd, col in phases:
        add_rect(s, lx, 1.72, 3.85, 2.38, fill=PANEL2, line=col, line_w=1.8)
        add_text(s, lx + 0.22, 1.9, 3.4, 0.3, tag, size=11, bold=True, color=col)
        add_text(s, lx + 0.22, 2.23, 3.4, 0.4, hd, size=18, bold=True, color=TEXT)
        add_text(s, lx + 0.22, 2.7, 3.4, 1.25, bd, size=11.3, color=MUTED)

    add_rect(s, 0.55, 4.42, 12.23, 2.35, fill=PANEL, line=TEAL)
    add_text(s, 0.85, 4.62, 11.6, 0.4, "Complete IEDC Summit 2026 Submission Contents (IEDC_Balaharish_Saravanan.zip)", size=15, bold=True, color=MINT)
    add_bullets(s, 0.85, 5.1, 11.6, 1.5, [
        ("Editable 20-Slide PPTX + Printable Brief", "CHRONOS_STEEL_v5_IEDC_Summit_2026.pptx (12 embedded 300-DPI figures) + 2-page PDF-ready EXECUTIVE_REPORT.html."),
        ("10 Executed RapidMiner Workflows + Raw Dataset", "data/Steel_industry_data.csv + Stages 00–05 (incl. 35k k-Means + AD), walk_forward_64, peak_warning, lead_time, advanced."),
        ("Edge Artifact + Offline Command Center", "results/furnace_ssm_v5_edge.ts (341 KB, err=0.0) + interactive results/command_center.html (with v5 Research Suite!)."),
        ("Automated Verification & Open Repo", "28/28 pytest checks · YouTube Demo Video (5–15 min) · github.com/balax-24/chronos-steel-siemens-dataquest-2026"),
    ], size=11.2, space_after=6)

    out = Path("CHRONOS_STEEL_v5_IEDC_Summit_2026.pptx")
    prs.save(str(out))
    print(f"Wrote {out} ({out.stat().st_size} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
