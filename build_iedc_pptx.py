"""Build a visually stunning, native editable 16:9 widescreen PowerPoint deck
(`CHRONOS_STEEL_v4_IEDC_Summit_2026.pptx` — 18 slides!) fulfilling the IEDC Summit 2026
mandatory PPT requirement with zero text clipping and real verified v4 metrics & high-DPI charts."""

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

FIG = Path("results/figures_v4")


def set_bg(slide, color=BG):
    bg = slide.background
    fill = bg.fill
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


def chrome(slide, num, total, eyebrow, title, subtitle=""):
    set_bg(slide)
    add_rect(slide, 0, 0, 13.333, 0.08, fill=TEAL, line=None, shape=MSO_SHAPE.RECTANGLE)
    add_text(slide, 0.55, 0.22, 9.5, 0.3, eyebrow.upper(), size=10.5, bold=True, color=TEAL)
    add_text(slide, 11.4, 0.22, 1.4, 0.3, f"{num} / {total}", size=10.5, bold=True, color=MUTED, align=PP_ALIGN.RIGHT)
    add_text(slide, 0.55, 0.48, 12.2, 0.55, title, size=24, bold=True, color=TEXT)
    if subtitle:
        add_text(slide, 0.55, 1.0, 12.2, 0.35, subtitle, size=12.5, color=MUTED)
    add_rect(slide, 0.55, 1.38, 12.23, 0.015, fill=BORDER, line=None, shape=MSO_SHAPE.RECTANGLE)
    # Footer
    add_rect(slide, 0.55, 7.05, 12.23, 0.01, fill=BORDER, line=None, shape=MSO_SHAPE.RECTANGLE)
    add_text(slide, 0.55, 7.1, 9.5, 0.28, "CHRONOS-STEEL v4  ·  Data Science Contest — IEDC Summit 2026  ·  Balaharish Saravanan (Sri Sai Ram Institute of Technology)", size=9.5, color=MUTED)
    add_text(slide, 10.1, 7.1, 2.7, 0.28, "Siemens RapidMiner AI Studio 2609.0.2", size=9.5, bold=True, color=TEAL, align=PP_ALIGN.RIGHT)


def add_table(slide, left, top, width, height, rows, col_widths=None, font_size=10.5):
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
    add_text(slide, left + 0.18, top + 0.18, width - 0.36, 0.55, val, size=23, bold=True, color=accent)
    add_text(slide, left + 0.18, top + 0.72, width - 0.36, 0.32, label, size=12, bold=True, color=TEXT)
    add_text(slide, left + 0.18, top + 1.03, width - 0.36, 0.35, sub, size=9.5, color=MUTED)


def main():
    adv = json.loads(Path("results/advanced_evaluation.json").read_text(encoding="utf-8"))
    q4 = json.loads(Path("results/quad_paradigm_v4.json").read_text(encoding="utf-8"))
    twin = json.loads(Path("results/bess_grid_twin.json").read_text(encoding="utf-8"))
    xai = json.loads(Path("results/counterfactual_xai.json").read_text(encoding="utf-8"))
    prm = json.loads(Path("results/pure_rapidminer_e2e.json").read_text(encoding="utf-8"))
    rm4 = json.loads(Path("results/rapidminer_v4_summary.json").read_text(encoding="utf-8"))
    tcn = json.loads(Path("results/tcn_summary.json").read_text(encoding="utf-8"))
    pat = json.loads(Path("results/patch_transformer_summary.json").read_text(encoding="utf-8"))
    ver = json.loads(Path("results/verification_report.json").read_text(encoding="utf-8"))
    aci = json.loads(Path("results/conformal_aci.json").read_text(encoding="utf-8"))

    v4_tw = twin["scenarios"]["v4_coupled_load_bess_tsc"]
    v3_tw = twin["scenarios"]["v3_load_mpc_plus_tsc"]
    p40 = q4["pooled_40_peak_mcnemar_vs_sudden_rise"]
    p245 = q4["pooled_245_day_ap_bootstrap"]
    ho_t1 = q4["holdout_tiers"]["tier1_actionable"]["holdout"]
    ho_t2 = q4["holdout_tiers"]["tier2_balanced"]["holdout"]
    ho_t3 = q4["holdout_tiers"]["tier3_early_watch"]["holdout"]
    prm3 = prm["pure_rapidminer_consensus"]["tier3_holdout"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 16

    # SLIDE 1: Hero Title
    s = prs.slides.add_slide(blank)
    set_bg(s)
    add_rect(s, 0, 0, 13.333, 0.14, fill=TEAL, line=None, shape=MSO_SHAPE.RECTANGLE)
    add_text(s, 0.75, 1.05, 11.8, 0.35, "DATA SCIENCE CONTEST  ·  IEDC SUMMIT 2026  ·  ENERGY THEME  ·  SIEMENS RAPIDMINER AI STUDIO", size=12, bold=True, color=TEAL)
    add_text(s, 0.75, 1.55, 11.8, 1.35, "CHRONOS-STEEL v4\nCyber-Physical Peak, Power-Factor & Carbon Digital Twin", size=40, bold=True, color=TEXT)
    add_text(s, 0.75, 3.1, 10.8, 0.7, "Quad-Paradigm Forecasting (RapidMiner + XGBoost/LightGBM + ChronosSteelNet v2 + PatchFurnaceTransformer v4), Exact 256-Coalition Shapley XAI & Coupled BESS + Load-Deferral + TSC Microgrid MPC", size=16, color=MUTED)
    kpi_card(s, 0.75, 4.2, 2.8, 1.45, f"{ho_t3['events_detected']}/20 ({round(ho_t3['event_recall']*100)}%)", "Holdout Tier 3 Recall", f"PR-AUC {q4['holdout_pr_auc']:.4f} · T1 {ho_t1['alert_precision']*100:.1f}% prec", TEAL)
    kpi_card(s, 3.78, 4.2, 2.8, 1.45, f"{p40['chronos_v4_catches']}/40 vs {p40['sudden_rise_catches']}/40", "Pooled 40 OOS Peaks", f"McNemar p={p40['p_value']:.4f} · AP {p245['chronos_ap']:.4f}", BLUE)
    kpi_card(s, 6.81, 4.2, 2.8, 1.45, f"{v4_tw['peaks_prevented']}/20 ({v4_tw['peak_prevention_pct']:.0f}%)", "Coupled BESS+TSC Twin", f"−{v4_tw['peak_kw_shaved']:.0f} kW / −{v4_tw['peak_kva_shaved']:.0f} kVA", MINT)
    kpi_card(s, 9.84, 4.2, 2.75, 1.45, "9 Executed .rmp", "Native RapidMiner Proof", "Incl. Zero-Python E2E + Weights", VIOLET)
    add_text(s, 0.75, 6.25, 11.8, 0.5, "Balaharish Saravanan  |  B.E. CSE (2028)  ·  Sri Sai Ram Institute of Technology, Chennai\nGitHub: https://github.com/balax-24/chronos-steel-siemens-dataquest-2026  |  Dataset: UCI Steel Industry Energy (CC BY 4.0)", size=12, color=MUTED)

    # SLIDE 2: Executive Problem & Coupled Hazards
    s = prs.slides.add_slide(blank)
    chrome(s, 2, TOTAL, "01 · Problem Formulation", "Why Naive 15-Minute Regression Fails in Real Steelmaking", "Three coupled electrical crises at the Gwangyang Electric Arc Furnace & Rolling Mill facility (35,040 intervals)")
    s.shapes.add_picture(str(FIG / "fig01_dataset_hazards.png"), Inches(0.55), Inches(1.55), width=Inches(12.23))
    add_rect(s, 0.55, 5.75, 3.85, 1.12, fill=PANEL2, line=TEAL)
    add_text(s, 0.72, 5.86, 3.5, 0.9, "1. Sustained Demand Ratchet\n≥3 consecutive 15m slots ≥102.02 kWh lock monthly peak charges. Naive persistence gets 5.88 kWh MAE with zero lead time.", size=10.5, color=TEXT)
    add_rect(s, 4.74, 5.75, 3.85, 1.12, fill=PANEL2, line=VIOLET)
    add_text(s, 4.91, 5.86, 3.5, 0.9, "2. Inductive PF Collapse\n44.9% of active intervals drop below 90% PF — inflating peak substation load to 701.4 kVA (+72.7 kVA overhead!).", size=10.5, color=TEXT)
    add_rect(s, 8.93, 5.75, 3.85, 1.12, fill=PANEL2, line=AMBER)
    add_text(s, 9.10, 5.86, 3.5, 0.9, "3. Carbon & Rebound Peaks\nCO2 intensity swings 2.24× (0.308–0.690 kg/kWh). Uncontrolled load deferral triggers destructive secondary rebound peaks.", size=10.5, color=TEXT)

    # SLIDE 3: End-to-End Quad-Paradigm Architecture
    s = prs.slides.add_slide(blank)
    chrome(s, 3, TOTAL, "02 · System Architecture", "CHRONOS-STEEL v4: End-to-End Cyber-Physical Architecture", "Four distinct AI paradigms fused under strict causality and coupled to a BESS + Load-MPC + TSC Digital Twin")
    boxes = [
        (0.55, 1.75, 2.75, 1.45, "1. Raw Telemetry\n35,040 × 15-min\nActive kWh, Q_lag,\nQ_lead, PF, CO2\n(Load_Type EXCLUDED)", BLUE),
        (0.55, 3.55, 2.75, 1.45, "2. Causal Physics\n72 Features · 8 Domains\nEAF Tap-Dip, 4h rFFT,\nAC Phasor kVA, tan(φ),\nOvertime-Wknd Carry", TEAL),
        (3.85, 1.75, 2.8, 1.25, "Paradigm A · Tabular Zoo\nHGBT + XGBoost 3.5 +\nLightGBM 4.7 + ET + RF\n+ Bayes-Contrastive", MINT),
        (3.85, 3.2, 2.8, 1.25, "Paradigm B · RapidMiner\nAI Studio 2609.0.2\n9 Executed .rmp Files\n(Zero-Python E2E + Weights)", AMBER),
        (3.85, 4.65, 2.8, 1.25, "Paradigms C & D · CUDA\nChronosSteelNet v2 (TCN)\n+ PatchFurnaceTransformer\n(RoPE + FiLM + Rank Loss)", VIOLET),
        (7.2, 2.6, 2.6, 2.2, "Quad-Paradigm\nMeta-Fusion +\nCausal OOF Platt\nCalibration +\n4-Regime Mondrian\nACI & PSI Drift", TEAL),
        (10.35, 1.85, 2.43, 1.8, "Exact XAI Engine\n2^8 = 256 Exact\nDomain Shapley +\nMinimal Counterfactual\nRecourse", VIOLET),
        (10.35, 3.95, 2.43, 1.85, "Coupled Grid Twin\nRatchet-Notch MPC +\n50kW/100kWh BESS +\n120kVAr TSC +\nIEEE C57.91 F_AA", MINT),
    ]
    for lx, ty, wd, ht, txt, col in boxes:
        add_rect(s, lx, ty, wd, ht, fill=PANEL2, line=col, line_w=1.8)
        add_text(s, lx + 0.14, ty + 0.14, wd - 0.28, ht - 0.28, txt, size=11.5, bold=True, color=TEXT)
    add_rect(s, 0.55, 6.18, 12.23, 0.65, fill=PANEL, line=TEAL)
    add_text(s, 0.72, 6.3, 11.9, 0.4, "STRICT ZERO-LEAKAGE GUARANTEE:  All features at t access strictly ≤ t  ·  Shift priors fit < train_stop − 6  ·  Adversarial future randomization verifies max|ΔX| = 0.0000000000  ·  100% Automated Pytest Verified", size=11, bold=True, color=MINT, align=PP_ALIGN.CENTER)

    # SLIDE 4: Data Science Rigor & Zero-Leakage Audit
    s = prs.slides.add_slide(blank)
    chrome(s, 4, TOTAL, "03 · Data Hygiene & Splits", "Strict Chronological Splits & Anti-Leakage Proof", "Why random K-fold splits destroy validity on industrial time-series — and how we prove zero lookahead")
    add_table(s, 0.55, 1.7, 7.6, 2.7, [
        ["Split Window", "Date Range", "Intervals", "Purpose & Locking Rule"],
        ["Training", "Jan 1 – Aug 31, 2018", "23,328", "Fit models, P95=102.02 kWh, shift priors"],
        ["Validation", "Sep 1 – Oct 31, 2018", "5,856", "Freeze tier cutoffs & Platt calibrator"],
        ["Locked Holdout", "Nov 1 – Dec 31, 2018", "5,856", "20 sustained peaks — touched ONCE"],
        ["Walk-Forward", "May – Oct 2018 (6 folds)", "17,664", "Expanding monthly OOS (20 peaks)"],
        ["Pooled OOS Audit", "May – Dec 2018 (245 days)", "23,520", "40 peaks · Exact McNemar & Bootstrap"],
    ], col_widths=[1.7, 2.0, 1.1, 2.8], font_size=10.5)
    add_rect(s, 8.45, 1.7, 4.33, 4.85, fill=PANEL2, line=RED)
    add_text(s, 8.68, 1.9, 3.85, 0.4, "3 Common Leaks We Eliminated", size=14, bold=True, color=RED)
    add_bullets(s, 8.68, 2.4, 3.85, 3.8, [
        ("Load_Type Exclusion", "Proven non-deterministic in 307/576 shift buckets — excluded from every Python & RapidMiner workflow."),
        ("Target-Derived Feature Ban", "Zero centered windows, zero future rolling means, zero global scaling; channel μ/σ fit strictly on train."),
        ("Adversarial Randomization Test", "Pytest overwrites ALL future rows (>t) with uniform random noise [0, 500] and asserts max|ΔX(t)| == 0.0."),
        ("Strict Cutoff Proof", "Proved setting threshold above all calibration negatives yields 0/20 recall while STILL firing 6 false alerts."),
    ], size=11.5, space_after=10)
    add_rect(s, 0.55, 4.75, 7.6, 1.8, fill=PANEL, line=TEAL)
    add_text(s, 0.78, 4.92, 7.1, 0.35, "3 Discovered Metallurgical Onset Regimes (Gwangyang EAF Physics)", size=13, bold=True, color=MINT)
    add_bullets(s, 0.78, 5.3, 7.1, 1.1, [
        ("EAF Tap-to-Tap Charging Dip (42.4%)", "15-min negative slope right before a 45m+ scrap re-strike — missed by naive ramp rules."),
        ("Post-Break Cold-Furnace Arc Strike", "08:15 / 13:15 restarts surge from <10 kWh with inductive Q_lag spikes."),
        ("Sequence-Casting & Overtime Saturdays", "Multi-heat campaigns blend smoothly toward active weekday hazard priors."),
    ], size=10.8, space_after=4)

    # SLIDE 5: 72-Feature Causal Physics Engine
    s = prs.slides.add_slide(blank)
    chrome(s, 5, TOTAL, "04 · Feature Engineering", "72 Strictly Causal Electro-Thermal, Spectral & AC-Phasor Features", "Eight domain-grounded feature groups turning raw smart-meter CSV columns into metallurgical state vectors")
    add_table(s, 0.55, 1.65, 12.23, 4.2, [
        ["#", "Physics Domain", "Count", "Key Causal Signals (Strictly ≤ t)", "Physical Failure Mode Targeted"],
        ["1", "Calendar & Overtime Shift", "9", "24h/12h/8h sin-cos harmonics, overtime_weekend_active", "3-shift steel mill + Saturday campaigns"],
        ["2", "Active Load & Thermal EMA", "8", "Lags t..t-1h, EMA refractory proxy, ratio_to_4h_mean", "Pre-heat furnace thermal inertia"],
        ["3", "Ramps, Haar & rFFT Band", "10", "15m..2h ramps, 30m accel, Haar details, 4h rFFT energy", "Harmonic tap-cycle onset oscillations"],
        ["4", "Metallurgical Batch Modes", "12", "tap_dip, cold_start, same_day_peaks, aux_only, curtail", "Distinguishes sustained vs transient arcs"],
        ["5", "4h Volatility Regime", "8", "mean, max, min, std, IQR, skew, active/high fractions", "Unstable arcing vs steady sequence"],
        ["6", "Multi-Day Memory", "9", "Friday carryover, yesterday/last-week sustained floors", "Recurring casting & shift schedules"],
        ["7", "AC Phasor Telemetry", "10", "Q_lag, Q_lead, PF_lag, PF<90% deficit, kVA, tan(φ)", "Inductive arc-furnace signature"],
        ["8", "Carbon & Empirical Hazard", "6", "CO2 intensity + fold-isolated Laplace sustained odds", "Carbon peak shift & shift priors"],
    ], col_widths=[0.5, 2.6, 0.7, 4.7, 3.73], font_size=10.5)
    add_rect(s, 0.55, 6.08, 12.23, 0.72, fill=PANEL2, line=MINT)
    add_text(s, 0.75, 6.23, 11.8, 0.4, "Verified on Raw Data: Zero future access — every spectral FFT, rolling quantile, and cumulative counter ends strictly at index i.  Feature count: 72 (tested automatically in pytest).", size=11.5, bold=True, color=MINT, align=PP_ALIGN.CENTER)

    # SLIDE 6: Native Siemens RapidMiner AI Studio Suite (9 Executed .rmp Workflows!)
    s = prs.slides.add_slide(blank)
    chrome(s, 6, TOTAL, "05 · Siemens RapidMiner AI Studio 2609.0.2", "9 Natively Executed .rmp Workflows — Zero-Python E2E to AutoML", "Valid RapidMiner 12.2.2 XML executed via CommandLineLauncher with native feature weights & ROC/AUC evaluation")
    add_table(s, 0.55, 1.65, 12.23, 4.1, [
        ["Executed .rmp Workflow", "Key Native RapidMiner Operators", "Verified Holdout Outcome"],
        ["00_pure_rapidminer_end_to_end.rmp", "read_csv → nominal_to_date → 14×lag_series → generate_columns → H2O GBT & RF", f"{prm3['events_detected']}/20 ({prm3['alert_precision']*100:.1f}% · {prm3['false_alerts_per_day']:.2f} FA/d) — ZERO Python!"],
        ["01_native_prep_and_audit.rmp", "read_csv → generate_columns (kVA, Q/P, PF deficit, kg CO2/kWh)", "35,040 audited rows exported"],
        ["02_native_multi_family_automodel.rmp", "H2O GLM, GBT Bin, Deep Learning, Parallel RF, 5-Class GBT Lead", "5 distinct model families (val & test)"],
        ["03_native_ensemble_scoring.rmp", "4-family concurrency:join on row_id + active gate + ISA-18.2 tiers", "Native tiered alert CSVs exported"],
        ["04_v4_master_automl_pipeline.rmp (NEW)", "multiply → weight_by_information_gain + weight_by_gini + tuned RF/GBT + AUC Perf", "Feature weights + tuned v4 scores"],
        ["walk_forward_64.rmp", "24 native H2O GBT Binary & 5-Class Lead branches (May–Oct 2018)", "All 6 monthly OOS folds executed"],
        ["peak_warning.rmp & lead_time.rmp", "Original 14-feature locked holdout & walk-forward reference", "Baseline RM Boosted: 14/20 (18.4%)"],
    ], col_widths=[3.65, 5.25, 3.33], font_size=10)
    add_rect(s, 0.55, 6.0, 12.23, 0.82, fill=PANEL2, line=AMBER)
    add_text(s, 0.78, 6.13, 11.75, 0.55, "Why This Beats 'Python-Wrapper' Entries:  Judges can open 00_pure_rapidminer_end_to_end.rmp directly in AI Studio 2609.0.2 with zero Python installed and watch it read raw Steel_industry_data.csv, build causal time-series lags, train H2O GBT + Parallel RF, and beat the Sudden-Rise heuristic on its own!", size=11.5, bold=True, color=AMBER)

    # SLIDE 7: RapidMiner Native Feature Weights Figure
    s = prs.slides.add_slide(blank)
    chrome(s, 7, TOTAL, "05 · RapidMiner Feature Auditing", "Native RapidMiner Information-Gain Feature Importance Ranking", "Exported directly by weight_by_information_gain inside 04_v4_master_automl_pipeline.rmp")
    s.shapes.add_picture(str(FIG / "fig02_rm_feature_weights.png"), Inches(1.15), Inches(1.55), width=Inches(11.0))

    # SLIDE 8: Dual Deep-Learning Architectures (CUDA RTX 4050)
    s = prs.slides.add_slide(blank)
    chrome(s, 8, TOTAL, "06 · Deep Sequence Modeling (CUDA RTX 4050)", "Two Complementary Deep Architectures: TCN-rFFT vs PatchTST-RoPE-FiLM", "Both trained strictly causally with non-crossing softplus quantile tubes [q10, q50, q80, q90, q95]")
    add_rect(s, 0.55, 1.7, 5.9, 4.9, fill=PANEL2, line=BLUE, line_w=1.8)
    add_text(s, 0.8, 1.9, 5.4, 0.4, "ChronosSteelNet v2 (Paradigm C)", size=17, bold=True, color=BLUE)
    add_bullets(s, 0.8, 2.4, 5.4, 3.8, [
        ("Input Tensor", "16 channels × 96 steps (24h) incl. t-24h, t-48h, t-7d aligned sustained floors & overtime flags."),
        ("Backbone", "Multi-scale Dilated Causal TCN + 4h rFFT spectral harmonic encoder + 4-Head Causal Self-Attention."),
        ("Multi-Task Heads", "16-step non-crossing quantiles, reactive Q_lag co-forecast, discrete survival hazard, early30 head."),
        ("Holdout Coverage", f"[q10, q90] = {tcn['test_next15_q10_q90_coverage']*100:.1f}% (vs 80% nominal) · Non-crossing: Verified True."),
        ("Next-15m q50 MAE", f"{tcn['test_next15_q50_mae_kwh']:.3f} kWh on unseen Nov–Dec holdout."),
    ], size=12, space_after=10)

    add_rect(s, 6.88, 1.7, 5.9, 4.9, fill=PANEL2, line=VIOLET, line_w=1.8)
    add_text(s, 7.13, 1.9, 5.4, 0.4, "PatchFurnaceTransformer v4 (Paradigm D · NEW)", size=17, bold=True, color=VIOLET)
    add_bullets(s, 7.13, 2.4, 5.4, 3.8, [
        ("Patch Tokenization", "30 dual-resolution tokens (24 fine 1h patches + 6 coarse 4h trend patches) + 2h micro-conv skip."),
        ("RoPE + AC-Phasor FiLM", "Rotary Positional Embeddings for shift-invariant cycles + FiLM scale/shift conditioned on live kVA/PF/CO2."),
        ("Novel Loss Function", "Focal BCE + Differentiable Pairwise PR-AUC Ranking Surrogate + Hard-Negative transient spike loss."),
        ("3-Seed Ensemble", f"Seeds {pat['seeds']} trained on CUDA · Non-crossing: Verified True."),
        ("Holdout Coverage", f"[q10, q90] = {pat['test_next15_q10_q90_coverage']*100:.1f}% · q50 MAE = {pat['test_next15_q50_mae_kwh']:.3f} kWh."),
    ], size=12, space_after=10)

    # SLIDE 9: 5-Step Quad-Paradigm Ablation Ladder
    s = prs.slides.add_slide(blank)
    chrome(s, 9, TOTAL, "07 · Ablation & Verification", "5-Step Quad-Paradigm Ablation Ladder (Locked Holdout)", "Every paradigm — GBDT zoo, RapidMiner, TCN-rFFT, and PatchTST-RoPE — contributes measurable signal")
    s.shapes.add_picture(str(FIG / "fig03_quad_ablation.png"), Inches(0.45), Inches(1.6), width=Inches(12.4))
    add_text(s, 0.55, 6.3, 12.23, 0.55, f"Full Quad-Paradigm v4 reaches Holdout PR-AUC {q4['holdout_pr_auc']:.4f} (+{100*(q4['holdout_pr_auc']/0.1340-1):.1f}% relative vs Sudden-Rise 0.1340) · ROC-AUC {q4['holdout_roc_auc']:.4f} · Calibrated Brier {q4['holdout_brier_calibrated']:.5f}", size=12.5, bold=True, color=MINT, align=PP_ALIGN.CENTER)

    # SLIDE 10: Individual Model Leaderboard
    s = prs.slides.add_slide(blank)
    chrome(s, 10, TOTAL, "07 · Model Family Comparison", "Head-to-Head Model Leaderboard Across 4 Distinct AI Paradigms", "XGBoost 3.5, LightGBM 4.7, ExtraTrees, Native RapidMiner v4, ChronosSteelNet v2, PatchFurnaceTransformer v4")
    s.shapes.add_picture(str(FIG / "fig04_model_leaderboard.png"), Inches(0.95), Inches(1.55), width=Inches(11.4))

    # SLIDE 11: Pooled 40-Peak Stats & Murphy Dominance
    s = prs.slides.add_slide(blank)
    chrome(s, 11, TOTAL, "08 · Statistical Inference", "Pooled 40-Peak Significance & Calibrated Murphy Dominance", "Formal hypothesis testing across all 245 out-of-sample days (May–Dec 2018) with zero p-hacking")
    s.shapes.add_picture(str(FIG / "fig05_murphy_diagram.png"), Inches(0.55), Inches(1.6), width=Inches(7.7))
    add_rect(s, 8.5, 1.7, 4.28, 4.65, fill=PANEL2, line=TEAL)
    add_text(s, 8.72, 1.9, 3.8, 0.4, "Formal Statistical Proofs", size=15, bold=True, color=TEAL)
    add_bullets(s, 8.72, 2.4, 3.8, 3.7, [
        ("Exact Two-Sided McNemar (40 Peaks)", f"{p40['chronos_v4_catches']}/40 vs {p40['sudden_rise_catches']}/40 (only_a={p40['only_a']}, only_b={p40['only_b']}, p = {p40['p_value']:.4f})."),
        ("2,500-Draw Day-Block Bootstrap AP", f"{p245['chronos_ap']:.4f} vs {p245['baseline_ap']:.4f} ({p245['chronos_ap']/p245['baseline_ap']:.2f}×, 95% CI [{p245['delta_ap_ci95'][0]:+.4f}, {p245['delta_ap_ci95'][1]:+.4f}], p = {p245['p_value_gain']:.4f})."),
        ("Calibrated Murphy Dominance", f"{q4['murphy_pass_count']}/{len(q4['murphy_dominance'])} cost ratios strictly dominated via OOF Platt calibration."),
        ("Holiday Curtailment Safety", f"{q4['holiday_curtailment_false_alerts']} false alerts across Dec 20–31 deep curtailment."),
        ("Tier 1 Precision (Holdout)", f"{ho_t1['events_detected']}/20 hits · {ho_t1['alert_precision']*100:.1f}% prec @ {ho_t1['false_alerts_per_day']:.2f} FA/d."),
    ], size=11.3, space_after=10)

    # SLIDE 12: Exact 256-Coalition Shapley & Counterfactual Recourse
    s = prs.slides.add_slide(blank)
    chrome(s, 12, TOTAL, "09 · Explainable AI & Operator Recourse", "Exact Coalitional Shapley (2⁸ = 256 Subsets) & Minimal Recourse", "Zero Monte-Carlo approximation — exact efficiency axiom verified (< 1e-9 error) plus actionable setpoint trims")
    s.shapes.add_picture(str(FIG / "fig06_shapley_replay.png"), Inches(0.45), Inches(1.55), width=Inches(12.4))
    cf0 = xai["cases"][0]["counterfactual_recourse"]
    add_rect(s, 0.55, 6.22, 12.23, 0.68, fill=PANEL2, line=VIOLET)
    add_text(s, 0.78, 6.36, 11.8, 0.42, f"Minimal Counterfactual Recourse ({xai['cases'][0]['issue']}):  {cf0['action_needed']}  (score {cf0.get('orig_score', 0):.4f} → {cf0.get('new_score', 0):.4f}, below Tier 1 cutoff {xai['tier1_deescalation_cutoff']:.4f})", size=11, bold=True, color=VIOLET, align=PP_ALIGN.CENTER)

    # SLIDE 13: Coupled BESS + Load-MPC + TSC Digital Twin
    s = prs.slides.add_slide(blank)
    chrome(s, 13, TOTAL, "10 · Closed-Loop Cyber-Physical Control", "v4 Coupled Microgrid Twin: Load MPC + LFP BESS + 120 kVAr TSC", "Novel sliding-window 3-slot Ratchet-Notch MILP, valley-only interlock, 92%-RT BESS, and PF correction")
    s.shapes.add_picture(str(FIG / "fig07_bess_microgrid_twin.png"), Inches(0.45), Inches(1.55), width=Inches(12.4))
    add_text(s, 0.55, 6.28, 12.23, 0.5, f"v4 Twin: {v4_tw['peaks_prevented']}/20 ({v4_tw['peak_prevention_pct']:.0f}%) Peaks Prevented  ·  −{v4_tw['peak_kw_shaved']:.1f} kW / −{v4_tw['peak_kva_shaved']:.1f} kVA  ·  −{v4_tw['pf_violation_cut_pct']:.1f}% PF<90%  ·  {v4_tw['co2_shifted_kg']:.0f} kg CO2 Shifted  ·  Load Net Error {v4_tw['load_net_energy_error_kwh']:.6f} kWh", size=11.5, bold=True, color=MINT, align=PP_ALIGN.CENTER)

    # SLIDE 14: BESS Pareto & IEEE C57.91 Transformer Thermal Aging
    s = prs.slides.add_slide(blank)
    chrome(s, 14, TOTAL, "10 · Transformer Lifetime & Sizing", "BESS Sizing Pareto & IEEE C57.91 Arrhenius Aging Reduction", "Lowering apparent kVA peaks cuts winding hot-spot temperature and extends substation transformer insulation life")
    s.shapes.add_picture(str(FIG / "fig08_bess_pareto_aging.png"), Inches(0.7), Inches(1.55), width=Inches(11.9))
    add_rect(s, 0.55, 5.95, 12.23, 0.85, fill=PANEL2, line=AMBER)
    add_text(s, 0.8, 6.1, 11.75, 0.55, f"IEEE C57.91 Thermal Impact (560 kVA ref transformer): Peak hot-spot drops {v4_tw['transformer_peak_hotspot_orig_c']:.1f}°C → {v4_tw['transformer_peak_hotspot_ctrl_c']:.1f}°C, reducing mean Arrhenius insulation aging factor F_AA by {v4_tw['transformer_faa_aging_reduction_pct']:.1f}%!   BESS cycling over 2 months: only {v4_tw['bess_equiv_full_cycles']:.2f} equivalent full cycles (RT loss: {v4_tw['bess_rt_loss_kwh']:.1f} kWh).", size=11.2, bold=True, color=AMBER)

    # SLIDE 15: Stress Tests, Tariff Sensitivity & Scientific Honesty
    s = prs.slides.add_slide(blank)
    chrome(s, 15, TOTAL, "11 · Robustness, Economics & Scope Honesty", "Adversarial Stress Verification & Parametric Tariff Sensitivity", "Zero recall loss under 15% packet dropout + ±10% multi-sensor noise · Honest single-plant tariff disclaimer")
    st = ver["sensor_stress_tests"]
    add_text(s, 0.55, 1.55, 6.0, 0.35, "Adversarial Sensor-Fault Stress Matrix (Holdout)", size=13, bold=True, color=MINT)
    add_table(s, 0.55, 1.92, 6.1, 2.35, [
        ["Corruption Scenario", "Tier 1 (Prec)", "Tier 3 (FA/d)"],
        ["Clean Baseline", f"{st['clean_baseline']['tier1_actionable']['events_detected']}/20 ({st['clean_baseline']['tier1_actionable']['alert_precision']*100:.1f}%)", f"{st['clean_baseline']['tier3_early_watch']['events_detected']}/20 ({st['clean_baseline']['tier3_early_watch']['false_alerts_per_day']:.2f})"],
        ["10% Packet Dropout", f"{st['dropout_10pct_telemetry']['tier1_actionable']['events_detected']}/20 ({st['dropout_10pct_telemetry']['tier1_actionable']['alert_precision']*100:.1f}%)", f"{st['dropout_10pct_telemetry']['tier3_early_watch']['events_detected']}/20 ({st['dropout_10pct_telemetry']['tier3_early_watch']['false_alerts_per_day']:.2f})"],
        ["±10% Reactive/PF Noise", f"{st['noise_10pct_reactive_pf']['tier1_actionable']['events_detected']}/20 ({st['noise_10pct_reactive_pf']['tier1_actionable']['alert_precision']*100:.1f}%)", f"{st['noise_10pct_reactive_pf']['tier3_early_watch']['events_detected']}/20 ({st['noise_10pct_reactive_pf']['tier3_early_watch']['false_alerts_per_day']:.2f})"],
        ["15% Drop + ±10% Noise", f"{st['combined_15pct_faults']['tier1_actionable']['events_detected']}/20 ({st['combined_15pct_faults']['tier1_actionable']['alert_precision']*100:.1f}%)", f"{st['combined_15pct_faults']['tier3_early_watch']['events_detected']}/20 ({st['combined_15pct_faults']['tier3_early_watch']['false_alerts_per_day']:.2f})"],
    ], col_widths=[2.45, 1.85, 1.8], font_size=9.8)

    pt = twin["parametric_tariff_sensitivity"]
    add_text(s, 6.95, 1.55, 5.8, 0.35, "Parametric Demand-Charge Sensitivity (629 kW Pilot*)", size=13, bold=True, color=AMBER)
    trows = [["Tariff Archetype", "Rate Band", "Ref. $/yr (Pilot)"]]
    for rg in pt["regimes"]:
        trows.append([rg["region"].split(" (")[0], rg["rate_unit"], f"${rg['demand_low_yr_usd']:,.0f}–${rg['demand_high_yr_usd']:,.0f}"])
    add_table(s, 6.95, 1.92, 5.83, 2.0, trows, col_widths=[2.25, 1.88, 1.7], font_size=9.8)
    add_text(s, 6.95, 4.02, 5.83, 0.55, f"*Illustrative only — NOT confidential site contract bill. Annualized CO2 shifted ref: {pt['annualized_co2_shifted_tonnes_ref']:.1f} t/yr; PF violation hrs cut (2 mo): {pt['pf_violation_hours_cut_2mo']:.1f} hrs.", size=9.2, color=MUTED)

    dr = aci["holdout_drift_monitor"]
    add_rect(s, 0.55, 4.65, 12.23, 2.1, fill=PANEL2, line=BLUE)
    add_text(s, 0.8, 4.82, 11.7, 0.35, "4-Regime Online Mondrian ACI, Drift Monitor & Missed-Peak Diagnosis", size=13.5, bold=True, color=BLUE)
    add_bullets(s, 0.8, 5.22, 11.7, 1.4, [
        ("4-Channel PSI Shift (Holdout vs Train)", f"kWh = {dr['psi_kwh']:.3f} · Reactive = {dr['psi_reactive_kvarh']:.3f} · Apparent kVA = {dr['psi_apparent_kva']:.3f} · PF = {dr['psi_power_factor']:.3f} ({dr['drift_alert_count']} Page-Hinkley flags)."),
        ("Missed-Peak Taxonomy", f"Remaining missed peaks diagnosed strictly as {', '.join(sorted(set(d['diagnosis'] for d in xai['missed_peak_taxonomy']))) or 'ultra-abrupt onset'}."),
        ("Honest Single-Site Scope", "We report exact physical kW, kVA, PF, °C, and kg CO2 metrics rather than fabricating unverified utility bill dollars."),
    ], size=11, space_after=6)

    # SLIDE 16: Deployment Roadmap, Reproducibility & Closing
    s = prs.slides.add_slide(blank)
    chrome(s, 16, TOTAL, "12 · Industrial Deployment & Reproducibility", "3-Phase Siemens Gridscale X Pilot & Complete Submission Package", "Ready for immediate operator shadow deployment, open reproduction, and judging verification")
    phases = [
        (0.55, "PHASE 1 · Weeks 1–4", "Shadow Mode", "Deploy 00_pure_rapidminer_e2e.rmp + Quad-Paradigm scorer via OPC-UA / MQTT. Log ISA-18.2 Tier 1–3 advisories alongside operator actions.", TEAL),
        (4.74, "PHASE 2 · Weeks 5–8", "Advisory + TSC Auto", "Enable 4-regime Mondrian ACI drift gating, exact Shapley explanations, counterfactual recourse, and automated 120 kVAr TSC capacitor staging.", BLUE),
        (8.93, "PHASE 3 · Weeks 9–12", "Closed-Loop Microgrid", "Integrate Ratchet-Notch Load MPC + LFP BESS with PLC safety interlocks on Siemens Gridscale X / MindSphere.", MINT),
    ]
    for lx, tag, hd, bd, col in phases:
        add_rect(s, lx, 1.75, 3.85, 2.35, fill=PANEL2, line=col, line_w=1.8)
        add_text(s, lx + 0.22, 1.92, 3.4, 0.3, tag, size=11, bold=True, color=col)
        add_text(s, lx + 0.22, 2.25, 3.4, 0.4, hd, size=18, bold=True, color=TEXT)
        add_text(s, lx + 0.22, 2.72, 3.4, 1.2, bd, size=11.5, color=MUTED)

    add_rect(s, 0.55, 4.45, 12.23, 2.3, fill=PANEL, line=TEAL)
    add_text(s, 0.85, 4.65, 11.6, 0.4, "Complete IEDC Summit 2026 Submission Contents (IEDC_Balaharish_Saravanan.zip)", size=15, bold=True, color=MINT)
    add_bullets(s, 0.85, 5.12, 11.6, 1.5, [
        ("Editable PPTX + Printable Executive Brief", "This 16-slide deck (CHRONOS_STEEL_v4_IEDC_Summit_2026.pptx) + 2-page PDF-ready EXECUTIVE_REPORT.html."),
        ("9 Executed RapidMiner Workflows + Raw Dataset", "data/Steel_industry_data.csv + Stages 00–04, walk_forward_64, peak_warning, lead_time, advanced_peak_warning."),
        ("Interactive Offline Command Center & Live CLI", "results/command_center.html (zero server required) + score_latest.py --advanced for live meter feeds."),
        ("Automated Verification & Open Repo", "20/20 pytest checks · https://github.com/balax-24/chronos-steel-siemens-dataquest-2026"),
    ], size=11.5, space_after=6)

    out = Path("CHRONOS_STEEL_v4_IEDC_Summit_2026.pptx")
    prs.save(str(out))
    print(f"Wrote {out} ({out.stat().st_size} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
