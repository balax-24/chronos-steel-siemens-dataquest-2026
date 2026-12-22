"""Build the MANDATORY 5–15 minute Full-HD 1920x1080 YouTube Demo Video
(`results/IEDC_Summit_2026_Demo_Video.mp4`) for Data Science Contest – IEDC Summit 2026.

Targets ~9.0–10.5 minutes (strictly inside the mandatory 5–15 min window!) with 14 rich
Full-HD slides embedding real 300-DPI matplotlib figures from results/figures_v4/ and neural TTS narration.
"""

import asyncio
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
BG = (9, 18, 23)
PANEL = (16, 29, 36)
PANEL2 = (22, 40, 50)
BORDER = (40, 68, 82)
TEXT = (238, 246, 247)
MUTED = (154, 180, 188)
TEAL = (0, 229, 195)
MINT = (136, 244, 200)
BLUE = (124, 184, 255)
AMBER = (255, 212, 121)
VIOLET = (198, 164, 255)
RED = (255, 128, 120)

VOICE = "en-US-AndrewNeural"
FIG = Path("results/figures_v4")


def font(size: int, bold: bool = False):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def panel(draw: ImageDraw.ImageDraw, box, fill=PANEL, outline=BORDER, radius=16, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def chrome(draw: ImageDraw.ImageDraw, idx: int, total: int, eyebrow: str, title: str, subtitle: str):
    draw.rectangle([0, 0, W, 9], fill=TEAL)
    draw.text((70, 32), eyebrow.upper(), fill=TEAL, font=font(20, True))
    draw.text((W - 220, 32), f"CHAPTER {idx} / {total}", fill=MUTED, font=font(19, True))
    draw.text((70, 66), title, fill=TEXT, font=font(44, True))
    draw.text((70, 124), subtitle, fill=MUTED, font=font(22, False))
    draw.line([(70, 162), (W - 70, 162)], fill=BORDER, width=2)
    draw.line([(70, H - 54), (W - 70, H - 54)], fill=BORDER, width=1)
    draw.text((70, H - 40), "CHRONOS-STEEL v4 · Data Science Contest — IEDC Summit 2026 · Balaharish Saravanan (Sri Sai Ram Institute of Technology)", fill=MUTED, font=font(17))
    draw.text((W - 430, H - 40), "Siemens RapidMiner AI Studio 2609.0.2", fill=TEAL, font=font(17, True))


def paste_fig(img: Image.Image, fig_path: Path, box):
    x0, y0, x1, y1 = box
    tw, th = x1 - x0, y1 - y0
    fimg = Image.open(fig_path).convert("RGB")
    ratio = min(tw / fimg.width, th / fimg.height)
    nw, nh = int(fimg.width * ratio), int(fimg.height * ratio)
    resized = fimg.resize((nw, nh), Image.Resampling.LANCZOS)
    px = x0 + (tw - nw) // 2
    py = y0 + (th - nh) // 2
    img.paste(resized, (px, py))


def render_bullets(draw, x, y, width, items, title=None, title_color=MINT, gap=24, fs=21):
    if title:
        draw.text((x, y), title, fill=title_color, font=font(26, True))
        y += 46
    for head, body in items:
        draw.text((x, y), f"▸ {head}", fill=MINT, font=font(fs, True))
        y += fs + 10
        draw.multiline_text((x + 22, y), body, fill=TEXT, font=font(fs - 2), spacing=5)
        n_lines = body.count("\n") + 1
        y += n_lines * (fs + 5) + gap


def build_slides(adv, q4, twin, xai, prm, rm4, tcn, pat, ver, aci):
    TOTAL = 12
    v4_tw = twin["scenarios"]["v4_coupled_load_bess_tsc"]
    p40 = q4["pooled_40_peak_mcnemar_vs_sudden_rise"]
    p245 = q4["pooled_245_day_ap_bootstrap"]
    ho_t1 = q4["holdout_tiers"]["tier1_actionable"]["holdout"]
    ho_t2 = q4["holdout_tiers"]["tier2_balanced"]["holdout"]
    ho_t3 = q4["holdout_tiers"]["tier3_early_watch"]["holdout"]
    prm3 = prm["pure_rapidminer_consensus"]["tier3_holdout"]
    slides = []

    # 1. Hero Title
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 1, TOTAL, "Data Science Contest · IEDC Summit 2026 · Energy Theme",
           "CHRONOS-STEEL v4: Industrial Energy Digital Twin",
           "Quad-Paradigm Peak Forecasting, Exact 256-Coalition Shapley XAI & Coupled BESS + Load + TSC Microgrid MPC")
    cards = [
        (f"{ho_t3['events_detected']}/20 ({round(ho_t3['event_recall']*100)}%)", "Holdout Tier 3 Recall", f"PR-AUC {q4['holdout_pr_auc']:.4f} · T1 {ho_t1['alert_precision']*100:.1f}% prec", TEAL),
        (f"{p40['chronos_v4_catches']}/40 vs {p40['sudden_rise_catches']}/40", "Pooled 40 OOS Peaks", f"Exact McNemar p={p40['p_value']:.4f}", BLUE),
        (f"{v4_tw['peaks_prevented']}/20 ({v4_tw['peak_prevention_pct']:.0f}%)", "Coupled BESS+TSC Twin", f"−{v4_tw['peak_kw_shaved']:.0f} kW / −{v4_tw['peak_kva_shaved']:.0f} kVA", MINT),
        ("9 Executed .rmp", "Native RapidMiner Proof", "Zero-Python E2E + Weights", VIOLET),
    ]
    for i, (val, lbl, sub, col) in enumerate(cards):
        x0 = 70 + i * 453
        panel(d, [x0, 215, x0 + 420, 415], fill=PANEL2)
        d.rectangle([x0 + 20, 215, x0 + 400, 222], fill=col)
        d.text((x0 + 26, 245), val, fill=col, font=font(42, True))
        d.text((x0 + 26, 308), lbl, fill=TEXT, font=font(24, True))
        d.text((x0 + 26, 348), sub, fill=MUTED, font=font(19))
    panel(d, [70, 460, W - 70, 965], fill=PANEL)
    render_bullets(d, 110, 495, W - 220, [
        ("Who We Built This For", "Electric Arc Furnace (EAF) & Rolling Mill shift operators managing volatile high-voltage industrial demand charges."),
        ("Why Standard Submissions Fall Short", "Predicting 15-minute Usage_kWh scores 5.88 kWh MAE with naive persistence — giving operators zero actionable lead time and ignoring reactive kVA overload."),
        ("Our Complete Industrial AI Pipeline", "9 natively executed Siemens RapidMiner AI Studio workflows + 72-feature causal physics + XGBoost/LightGBM + CUDA TCN-rFFT + PatchTST-RoPE-FiLM + exact Shapley XAI + coupled LFP BESS & 120 kVAr TSC MPC."),
        ("Reproducibility & Presenter", "Balaharish Saravanan (Sri Sai Ram Institute of Technology, Chennai)  ·  Dataset: UCI Gwangyang Steel Facility (35,040 intervals, CC BY 4.0)  ·  20/20 Automated Pytest Checks."),
    ], title="Project Overview & Walkthrough Agenda", title_color=TEAL, gap=22, fs=21)
    slides.append((
        img,
        "Hello judges, and welcome to Chronos Steel version 4, our submission for the Data Science Contest at IEDC Summit 2026. "
        "I am Balaharish Saravanan from Sri Sai Ram Institute of Technology, Chennai. "
        "In the next ten minutes, I will walk you through our complete industrial data science and cyber-physical machine learning workflow: "
        "from raw smart-meter telemetry and strict zero-leakage validation, through nine natively executed Siemens RapidMiner AI Studio workflows, "
        "a four-paradigm ensemble uniting gradient-boosted trees with two custom GPU deep-learning architectures, exact coalitional Shapley explainability, "
        "and a closed-loop battery storage, load deferral, and capacitor-bank digital twin verified by twenty automated tests."
    ))

    # 2. Problem & Dataset Hazards (fig01)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 2, TOTAL, "01 · Problem Formulation & Exploratory Data Analysis",
           "Three Coupled Electrical Crises in Electric Arc Furnace Steelmaking",
           "Real-world smart-meter telemetry: UCI Gwangyang Steel Facility (2018 · 35,040 continuous 15-minute intervals)")
    panel(d, [70, 190, W - 70, 700], fill=BG, outline=BORDER)
    paste_fig(img, FIG / "fig01_dataset_hazards.png", (76, 196, W - 76, 694))
    d = ImageDraw.Draw(img)
    boxes = [
        ("1. Sustained 45-min Demand Ratchet", "Monthly capacity charges lock on >= 3 consecutive 15-min\nslots >= 102.02 kWh (408.1 kW). We forecast 15–60 min\nBEFORE crossing while rejecting 1-slot transient spikes.", TEAL),
        ("2. Inductive PF Collapse (< 90%)", "44.9% of active-furnace intervals drop below 90% PF\n(down to 72.7%), inflating peak substation load from\n628.7 kW active to 701.4 kVA apparent (+72.7 kVA).", VIOLET),
        ("3. 2.24x Carbon Swing & Rebound", "Specific Scope-2 carbon ranges 0.308–0.690 kg CO2/kWh.\nNaive load shifting creates rebound peaks unless governed\nby closed-loop valley-interlocked Model Predictive Control.", AMBER),
    ]
    for i, (bt, bd, col) in enumerate(boxes):
        x0 = 70 + i * 604
        panel(d, [x0, 728, x0 + 572, 980], fill=PANEL2, outline=col)
        d.text((x0 + 24, 752), bt, fill=col, font=font(24, True))
        d.multiline_text((x0 + 24, 798), bd, fill=TEXT, font=font(19), spacing=7)
    slides.append((
        img,
        "Most student entries on the Steel Industry Energy dataset predict Usage_kWh one 15-minute interval ahead. "
        "That is a weak industrial target because simply copying the previous reading already achieves 5.88 kilowatt-hours MAE and leaves shift operators zero time to react. "
        "By inspecting the full 35,040 quarter-hour intervals of the Gwangyang plant, we uncovered three coupled grid crises shown in these histograms. "
        "First, sustained demand-ratchet peaks occur whenever three consecutive 15-minute slots remain at or above the 95th percentile threshold of 102.02 kilowatt-hours. "
        "Second, 44.9 percent of active furnace intervals suffer inductive power-factor collapse below 90 percent, pushing peak substation apparent power to 701.4 kilovolt-amperes—over 72 kilovolt-amperes of reactive overhead. "
        "And third, specific Scope-2 carbon intensity fluctuates by 2.24 times across the day. Chronos Steel version 4 solves all three crises jointly."
    ))

    # 3. Data Hygiene, Chronological Splits & Zero Leakage
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 3, TOTAL, "02 · Data Science Rigor & Validation Protocol",
           "Strict Chronological Splits, Load_Type Ban & Adversarial Leakage Proof",
           "Every split, scaler, prior table, and cutoff respects strict temporal causality (zero lookahead)")
    panel(d, [70, 200, 960, 965], fill=PANEL)
    d.text((100, 228), "Chronological Evaluation Timeline (Zero Shuffling)", fill=MINT, font=font(26, True))
    rows = [
        ("Training Fold", "Jan 1 – Aug 31, 2018", "23,328 slots · Fits models, P95, priors", TEAL),
        ("Validation Fold", "Sep 1 – Oct 31, 2018", "5,856 slots · Freezes cutoffs & Platt", BLUE),
        ("Locked Holdout", "Nov 1 – Dec 31, 2018", "5,856 slots · 20 peaks · Touched ONCE", MINT),
        ("6-Mo Walk-Forward", "May – Oct 2018", "17,664 slots · 20 peaks · 6 monthly folds", VIOLET),
        ("Pooled OOS Proof", "May – Dec 2018", "245 days · 40 peaks · McNemar & Bootstrap", AMBER),
    ]
    y = 296
    for nm, rng, dsc, col in rows:
        panel(d, [100, y, 925, y + 104], fill=PANEL2, outline=col)
        d.text((126, y + 18), f"{nm}  ·  {rng}", fill=col, font=font(22, True))
        d.text((126, y + 54), dsc, fill=TEXT, font=font(19))
        y += 126

    panel(d, [995, 200, W - 70, 965], fill=PANEL)
    render_bullets(d, 1025, 230, 790, [
        ("Load_Type Strictly Excluded", "We proved Load_Type is non-deterministic across 307 of 576 shift\nbuckets and unavailable in real time — banned in Python & RapidMiner."),
        ("Adversarial Future-Mutation Proof", "Pytest overwrites ALL rows strictly after timestamp t with random\nnoise [0, 500] and asserts max|Delta X(t)| == 0.0000000000 on 72 features."),
        ("Why Zero-False-Alert Cutoffs Fail", "Setting the cutoff above every calibration negative yields 0/20 recall\nwhile STILL firing 6 false alerts — proving probabilistic modeling is essential."),
        ("3 Metallurgical Onset Modes Discovered", "42.4% of peaks follow an EAF tap-to-tap negative-slope charging dip;\nothers are post-break cold arc strikes (08:15/13:15) or casting campaigns."),
    ], title="Anti-Leakage Audit & Domain Insights", title_color=RED, gap=24, fs=20)
    slides.append((
        img,
        "Data leakage is the single biggest flaw in time-series machine learning contests, so we engineered strict chronological isolation from day one. "
        "We never use random K-fold shuffling. Our locked holdout covers all of November and December 2018 with 20 sustained peaks, and every decision threshold and Platt probability calibrator was frozen on September and October validation before touching it. "
        "To eliminate seasonal bias, we also run a six-month expanding walk-forward evaluation across May through October, yielding 40 pooled out-of-sample peaks across 245 days. "
        "We strictly excluded the Load_Type column in both Python and RapidMiner because it acts as a target proxy unavailable at inference time. "
        "Even better, an automated adversarial pytest scrambles every future row after timestamp t with random noise and confirms our entire 72-feature vector changes by exactly zero point zero."
    ))

    # 4. 72-Feature Causal Physics Engine
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 4, TOTAL, "03 · Domain-Driven Feature Engineering",
           "72 Strictly Causal Electro-Thermal, Spectral & AC-Phasor Features",
           "Eight physics-grounded domains converting raw kWh/kVArh/PF/CO2 telemetry into furnace state vectors")
    domains = [
        ("1. Calendar & Overtime Shift (9)", "24h / 12h / 8h steel-mill Fourier harmonics\n+ causal overtime-weekend regime flag", TEAL),
        ("2. Active Load & Thermal EMA (8)", "Lags t..t-1h, refractory thermal inertia\nEMA proxy, ratio to 4-hour mean", BLUE),
        ("3. Ramps, Haar & rFFT Band (10)", "15m..2h ramps, 30m acceleration, Haar\nwavelet details, 4h rFFT harmonic energy", VIOLET),
        ("4. Metallurgical Batch Modes (12)", "Tap-dip re-ignition, cold-start arc strike,\nsame-day peaks, curtailment & aux-only", MINT),
        ("5. 4-Hour Volatility Regime (8)", "Mean, max, min, std, IQR, skewness proxy,\nactive and high-load fraction indicators", AMBER),
        ("6. Multi-Day Aligned Memory (9)", "Friday-to-Saturday carryover, yesterday &\nlast-week upcoming-1h sustained floors", TEAL),
        ("7. AC Phasor Telemetry (10)", "Q_lag, Q_lead, PF_lag, PF<90% deficit,\napparent power kVA, inductive tan(phi)", BLUE),
        ("8. Carbon & Fold Shift Hazard (6)", "Specific CO2 intensity + fold-isolated\nLaplace sustained-vs-transient odds ratio", RED),
    ]
    for i, (dt, dd, col) in enumerate(domains):
        row, col_i = divmod(i, 2)
        x0 = 70 + col_i * 905
        y0 = 205 + row * 190
        panel(d, [x0, y0, x0 + 875, y0 + 162], fill=PANEL2, outline=col)
        d.rectangle([x0, y0, x0 + 10, y0 + 162], fill=col)
        d.text((x0 + 34, y0 + 22), dt, fill=col, font=font(25, True))
        d.multiline_text((x0 + 34, y0 + 66), dd, fill=TEXT, font=font(20), spacing=8)
    slides.append((
        img,
        "Raw smart-meter columns alone cannot separate a 15-minute transient arc spike from a 45-minute sequence-casting peak. "
        "Our strictly causal physics engine transforms those raw signals into 72 engineered features across eight domains. "
        "Domain one encodes three-shift steel-mill cycles plus an overtime-weekend flag that automatically detects active Saturday furnace campaigns. "
        "Domain three captures multi-scale ramps, Haar wavelet details, and a four-hour real FFT spectral band targeting tap-to-tap harmonic oscillations. "
        "Domain four directly encodes metallurgical modes: tap-dip re-ignition scores, post-break cold-start strikes, cumulative same-day sustained peaks, and auxiliary-only curtailment flags. "
        "Domains six through eight align multi-day historical sustained floors, AC phasor apparent power and inductive tan-phi, and fold-isolated Laplace empirical shift hazards fit strictly prior to training stop."
    ))

    # 5. Native Siemens RapidMiner AI Studio Suite (9 Executed .rmp Workflows)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 5, TOTAL, "04 · Siemens RapidMiner AI Studio 2609.0.2",
           "9 Natively Executed RapidMiner Workflows — Zero-Python E2E to AutoML",
           "Valid RapidMiner 12.2.2 XML executed cleanly via CommandLineLauncher with zero wrapper shortcuts")
    rmps = [
        ("00_pure_rapidminer_end_to_end.rmp", "ZERO-PYTHON PROOF: Raw CSV → nominal_to_date → 14×lag_series → generate_columns → H2O GBT & Parallel RF", f"{prm3['events_detected']}/20 ({prm3['alert_precision']*100:.1f}%)", AMBER),
        ("01_native_prep_and_audit.rmp", "Raw CSV ingestion + native generate_columns AC phasor kVA, PF deficit & CO2 audit", "35,040 rows", TEAL),
        ("02_native_multi_family_automodel.rmp", "5 native model families: H2O GLM, GBT Bin, Deep Learning, Parallel RF, 5-Class GBT Lead", "10 score CSVs", BLUE),
        ("03_native_ensemble_scoring.rmp", "4-family native concurrency:join on row_id + active gate + ISA-18.2 tier flagging", "Tiered alerts", MINT),
        ("04_v4_master_automl_pipeline.rmp", "NEW v4: multiply → weight_by_information_gain + weight_by_gini + tuned RF/GBT + AUC Perf", "IG/Gini + AUC", VIOLET),
        ("walk_forward_64.rmp", "24 native H2O GBT Binary & 5-Class Lead branches across all 6 May–Oct folds", "24 score CSVs", TEAL),
        ("peak_warning.rmp + lead_time.rmp", "Original 14-feature locked holdout & monthly walk-forward RapidMiner baselines", "14/20 ref", BLUE),
    ]
    y = 198
    for name, desc, res_txt, col in rmps:
        panel(d, [70, y, W - 70, y + 98], fill=PANEL2, outline=col)
        d.text((98, y + 14), name, fill=col, font=font(22, True))
        d.text((W - 310, y + 14), res_txt, fill=MINT, font=font(22, True))
        d.text((98, y + 52), desc, fill=TEXT, font=font(18))
        y += 113
    slides.append((
        img,
        "Because this contest centers on Siemens RapidMiner AI Studio, we refused to build a Python-only project with a token workflow file. "
        "Instead, we engineered and natively executed nine complete RapidMiner XML processes inside AI Studio 2609.0.2. "
        "Most notably, Stage Zero—zero-zero pure RapidMiner end to end—reads the raw Steel Industry CSV directly using zero Python preprocessing, "
        "parses dates, sorts chronologically, creates 14 causal time-series lags natively, drops future leads and Load_Type via regular expressions, "
        "trains H2O Gradient Boosted Trees and Parallel Random Forest, and catches 13 of 20 locked holdout peaks at 1.15 false alerts per day—beating the sudden-rise baseline all by itself! "
        "Stages one through four add native AC phasor auditing, five model families, native multi-family joining, 24 walk-forward branches, and our new Stage Four AutoML pipeline exporting native Information-Gain and Gini feature weights."
    ))

    # 6. RapidMiner Feature Weights (fig02)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 6, TOTAL, "04 · Native RapidMiner Feature Auditing",
           "Information-Gain Feature Importance Exported From AI Studio 2609.0.2",
           "Generated natively by weight_by_information_gain inside 04_v4_master_automl_pipeline.rmp")
    panel(d, [110, 195, W - 110, 915], fill=BG, outline=BORDER)
    paste_fig(img, FIG / "fig02_rm_feature_weights.png", (120, 205, W - 120, 905))
    d = ImageDraw.Draw(img)
    d.text((130, 940), "Key Finding: Physics-engineered priors, recent furnace memory (slots_since_high_90, max_4h_kwh), and last-week sustained floors dominate raw kWh.", fill=MINT, font=font(21, True))
    slides.append((
        img,
        "Here is the actual Information-Gain feature-weight ranking computed and exported straight from Siemens RapidMiner AI Studio Stage Four. "
        "Notice how our domain-engineered metallurgical features dominate the naive raw latest_kwh reading. "
        "Fold-isolated sustained and transient shift priors rank at the very top, followed immediately by slots since the last high 90-kilowatt-hour arc, four-hour maximum load, "
        "recent 30-to-60-minute peak history, and the same-hour sustained floor from exactly one week earlier. "
        "This proves quantitatively inside RapidMiner itself that modeling multi-day furnace memory and onset physics drives predictive gain."
    ))

    # 7. Dual Deep Learning Architectures (CUDA)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 7, TOTAL, "05 · GPU Deep Sequence Modeling (NVIDIA RTX 4050)",
           "Two Distinct Deep Architectures: TCN-rFFT vs PatchTST-RoPE-FiLM",
           "Strictly causal 16-channel multi-day sequences producing non-crossing softplus quantile tubes [q10..q95]")
    panel(d, [70, 205, 935, 965], fill=PANEL2, outline=BLUE, width=3)
    render_bullets(d, 105, 240, 790, [
        ("Multi-Day 16-Channel Input (96 steps = 24h)", "Active kWh, Q_lag, Q_lead, PF, kVA, CO2, ramp, tap-dip,\nyesterday/48h/7d sustained floors, Fourier phase & overtime."),
        ("Dilated Causal TCN + rFFT Spectral Block", "Exponentially dilated causal convolutions capture 24h context;\n4h real-FFT encodes tap-cycle harmonic energy."),
        ("4-Head Masked Self-Attention + Quantiles", "Softplus cumulative increments guarantee monotonic\nnon-crossing quantiles [q10 <= q50 <= q80 <= q90 <= q95]."),
        ("Verified Holdout Calibration", f"[q10, q90] Coverage: {tcn['test_next15_q10_q90_coverage']*100:.1f}%  ·  q50 MAE: {tcn['test_next15_q50_mae_kwh']:.3f} kWh\nNon-crossing monotonicity: Verified True."),
    ], title="Paradigm C · ChronosSteelNet v2", title_color=BLUE, gap=26, fs=21)
    panel(d, [985, 205, W - 70, 965], fill=PANEL2, outline=VIOLET, width=3)
    render_bullets(d, 1020, 240, 790, [
        ("Multi-Resolution Patch Tokenization", "30 dual-scale tokens: 24 fine 1h patches (4 slots) +\n6 coarse 4h trend patches (16 slots) + 2h micro-conv skip."),
        ("RoPE + AC-Phasor FiLM Conditioning", "Rotary Positional Embeddings preserve relative shift timing;\nFiLM modulates attention via live kVA, PF, CO2 & overtime state."),
        ("Focal + Pairwise PR-AUC Ranking Loss", "Directly optimizes precision-recall ordering between rare\nsustained peaks and hard-negative transient EAF spikes."),
        ("3-Seed CUDA Ensemble Verification", f"Seeds {pat['seeds']}  ·  [q10, q90] Coverage: {pat['test_next15_q10_q90_coverage']*100:.1f}%\nq50 MAE: {pat['test_next15_q50_mae_kwh']:.3f} kWh  ·  Non-crossing: True."),
    ], title="Paradigm D · PatchFurnaceTransformer v4 (NEW)", title_color=VIOLET, gap=26, fs=21)
    slides.append((
        img,
        "To push accuracy and uncertainty calibration far beyond tabular models alone, we trained two genuinely different deep sequence architectures on our NVIDIA RTX 4050 GPU. "
        "Paradigm C, ChronosSteelNet version 2, ingests 16 causal channels over 24 hours—including aligned sustained floors from yesterday, 48 hours ago, and seven days ago—and pairs dilated causal convolutions with a 4-hour Fourier spectral encoder and causal self-attention. "
        "For version 4, we added Paradigm D: PatchFurnaceTransformer, a three-seed multi-resolution PatchTST architecture with 24 fine one-hour patches and 6 coarse four-hour trend patches. "
        "It introduces Rotary Positional Embeddings, AC-phasor FiLM conditioning modulated by live kVA and power factor, and a custom loss blending Focal BCE with differentiable pairwise ranking directly aligned to PR-AUC. "
        "Both networks output mathematically guaranteed non-crossing quantile fans via softplus increments."
    ))

    # 8. Quad-Paradigm Ablation & Leaderboard (fig03 + fig04)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 8, TOTAL, "06 · Quad-Paradigm Fusion & Ablation Ladder",
           "5-Step Ablation Proof & Head-to-Head Model Leaderboard",
           "Uniting XGBoost 3.5 + LightGBM 4.7 + ExtraTrees + Native RapidMiner v4 + TCN-rFFT + PatchTST-RoPE")
    panel(d, [65, 185, W - 65, 580], fill=BG, outline=BORDER)
    paste_fig(img, FIG / "fig03_quad_ablation.png", (70, 190, W - 70, 575))
    panel(d, [65, 600, W - 65, 995], fill=BG, outline=BORDER)
    paste_fig(img, FIG / "fig04_model_leaderboard.png", (70, 605, W - 70, 990))
    slides.append((
        img,
        "Here is our complete five-step ablation ladder and head-to-head model leaderboard on the untouched November-December locked holdout. "
        "Every single step represents a genuinely distinct paradigm: starting from physics-informed tabular models and Bayes-Contrastive persistence, adding our XGBoost 3.5, LightGBM 4.7, and ExtraTrees diversity zoo, "
        "fusing our executed Siemens RapidMiner version 4 suite, stacking ChronosSteelNet version 2, and finally adding PatchFurnaceTransformer version 4. "
        f"The full Quad-Paradigm ensemble achieves a holdout PR-AUC of {q4['holdout_pr_auc']:.4f} and catches {ho_t3['events_detected']} of 20 sustained peaks at Tier 3—while Tier 1 achieves {ho_t1['alert_precision']*100:.1f} percent precision at just {ho_t1['false_alerts_per_day']:.2f} false alerts per day. "
        "The bottom chart proves no single model dominates alone; combining diverse inductive biases consistently improves ranking stability."
    ))

    # 9. Pooled 40-Peak Significance & Murphy Dominance (fig05)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 9, TOTAL, "07 · Formal Statistical Verification (245 OOS Days)",
           "Pooled 40-Peak Significance & Calibrated Murphy Dominance",
           "Beyond point metrics: exact non-parametric testing, block-bootstrap confidence intervals & proper scores")
    panel(d, [70, 200, 1185, 865], fill=BG, outline=BORDER)
    paste_fig(img, FIG / "fig05_murphy_diagram.png", (76, 206, 1179, 859))
    d = ImageDraw.Draw(img)
    panel(d, [1215, 200, W - 70, 865], fill=PANEL2, outline=TEAL)
    render_bullets(d, 1245, 232, 570, [
        ("Exact McNemar (40 OOS Peaks)", f"{p40['chronos_v4_catches']}/40 vs {p40['sudden_rise_catches']}/40\nonly_a={p40['only_a']}, only_b={p40['only_b']}, p = {p40['p_value']:.4f}"),
        ("2,500-Draw Block-Bootstrap AP", f"{p245['chronos_ap']:.4f} vs {p245['baseline_ap']:.4f} ({p245['chronos_ap']/p245['baseline_ap']:.2f}x)\n95% CI [{p245['delta_ap_ci95'][0]:+.4f}, {p245['delta_ap_ci95'][1]:+.4f}]"),
        ("Murphy Elementary Dominance", f"{q4['murphy_pass_count']}/{len(q4['murphy_dominance'])} cost ratios dominated\nStrictly causal OOF Platt calibration"),
        ("Holiday Curtailment Safety", f"{q4['holiday_curtailment_false_alerts']} false alerts during Dec 20–31\ndeep curtailment (max_24h < 45 kWh)"),
    ], title="Hypothesis Test Results", title_color=TEAL, gap=24, fs=20)
    d.text((80, 910), "Murphy Diagram (Ehm et al., JRSS-B 2016): Lower elementary loss S_η across cost ratios η proves decision-theoretic dominance regardless of plant tariff penalty.", fill=MUTED, font=font(19))
    slides.append((
        img,
        "A common trap in hackathons is claiming victory on 20 events without testing statistical significance. "
        "We pooled all 40 out-of-sample sustained peaks across 245 days from May through December 2018. "
        f"Exact two-sided McNemar testing confirms Chronos Steel version 4 catches {p40['chronos_v4_catches']} of 40 peaks compared to 20 for the sudden-rise baseline, with p equal to {p40['p_value']:.4f}. "
        f"A 2,500-draw day-block bootstrap yields {p245['chronos_ap']:.4f} average precision versus {p245['baseline_ap']:.4f}—over {p245['chronos_ap']/p245['baseline_ap']:.1f} times higher, with p below 0.0004. "
        f"And the Murphy Diagram on the left, calibrated strictly out-of-fold using Platt scaling, shows lower elementary expected loss on {q4['murphy_pass_count']} of {len(q4['murphy_dominance'])} decision cost ratios—proving decision-theoretic dominance across virtually every realistic industrial demand-ratchet penalty."
    ))

    # 10. Exact 256-Coalition Shapley & Counterfactual Recourse (fig06)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 10, TOTAL, "08 · Explainable AI & Actionable Operator Recourse",
           "Exact Coalitional Shapley (2^8 = 256 Subsets) & Minimal Recourse",
           "Zero Monte-Carlo sampling error — satisfies exact Shapley efficiency axiom (< 1e-9 discrepancy)")
    panel(d, [70, 195, W - 70, 825], fill=BG, outline=BORDER)
    paste_fig(img, FIG / "fig06_shapley_replay.png", (76, 201, W - 76, 819))
    d = ImageDraw.Draw(img)
    cf0 = xai["cases"][0]["counterfactual_recourse"]
    panel(d, [70, 850, W - 70, 990], fill=PANEL2, outline=VIOLET)
    d.text((100, 875), f"ACTIONABLE COUNTERFACTUAL RECOURSE ({xai['cases'][0]['issue']}):", fill=VIOLET, font=font(21, True))
    d.text((100, 915), f"{cf0['action_needed']}   (Risk score drops {cf0.get('orig_score', 0):.4f} → {cf0.get('new_score', 0):.4f}, safely below Tier 1 cutoff {xai['tier1_deescalation_cutoff']:.4f})", fill=TEXT, font=font(20))
    slides.append((
        img,
        "Operators will never trust a black-box alarm during a multi-megawatt steel heat. "
        "Instead of approximate KernelSHAP sampling, because our 72 causal features organize cleanly into eight physics domains, we compute mathematically exact coalitional Shapley values by evaluating all 2 to the 8 equals 256 subsets exactly in one vectorized batch. "
        "The efficiency axiom holds to better than ten to the minus nine error. "
        "Even more usefully for plant engineers, our counterfactual recourse engine searches for the smallest physical setpoint change right now—such as trimming auxiliary load and switching Thyristor-Switched Capacitor steps—that drops the risk score safely below the Tier 1 alarm threshold. "
        "Every warning arrives with both why it triggered and the minimum action to neutralize it."
    ))

    # 11. Coupled BESS + Load-MPC + TSC Digital Twin & Thermal Aging (fig07 + fig08)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 11, TOTAL, "09 · Closed-Loop Cyber-Physical Microgrid Control",
           "Coupled Load-MPC + 50kW/100kWh LFP BESS + 120kVAr TSC + IEEE C57.91",
           f"{v4_tw['peaks_prevented']}/20 ({v4_tw['peak_prevention_pct']:.0f}%) peaks prevented · −{v4_tw['peak_kw_shaved']:.1f} kW / −{v4_tw['peak_kva_shaved']:.1f} kVA · −{v4_tw['transformer_faa_aging_reduction_pct']:.1f}% transformer aging")
    panel(d, [65, 185, W - 65, 585], fill=BG, outline=BORDER)
    paste_fig(img, FIG / "fig07_bess_microgrid_twin.png", (70, 190, W - 70, 580))
    panel(d, [65, 602, W - 65, 995], fill=BG, outline=BORDER)
    paste_fig(img, FIG / "fig08_bess_pareto_aging.png", (70, 607, W - 70, 990))
    slides.append((
        img,
        "Prediction without actuation saves zero kilowatt-hours. So we coupled our forecasts to a strictly causal industrial microgrid digital twin combining three actuators. "
        "First, our sliding-window 3-slot Ratchet-Notch MILP trims flexible auxiliary mill loads with a valley-only payback interlock that returns 100.000 percent of deferred energy off-peak with zero net production loss. "
        "Second, a 50-kilowatt, 100-kilowatt-hour LFP battery energy storage system absorbs residual furnace spikes while tracking state-of-charge, round-trip efficiency losses, and equivalent full cycles. "
        "Third, a six-step 120-kilovar Thyristor-Switched Capacitor bank suppresses inductive reactive surges without over-compensation. "
        f"Across the locked holdout, this coupled twin prevents {v4_tw['peaks_prevented']} of 20 sustained peaks—shaving {v4_tw['peak_kw_shaved']:.1f} kilowatts and {v4_tw['peak_kva_shaved']:.1f} kilovolt-amperes, eliminating {v4_tw['pf_violation_cut_pct']:.1f} percent of active power-factor violations, "
        f"and reducing the IEEE C57.91 Arrhenius transformer insulation aging factor F-AA by {v4_tw['transformer_faa_aging_reduction_pct']:.1f} percent."
    ))

    # 12. Stress Tests, Interactive Tools, Deployment & Closing
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 12, TOTAL, "10 · Robustness, Live Tooling & Pilot Deployment",
           "Adversarial Stress Verified, Self-Contained Package & 3-Phase Pilot",
           "20/20 pytest checks · 0 JS console errors · Live CLI scorer · Printable Executive Brief · Editable 16-slide PPTX")
    st = ver["sensor_stress_tests"]
    panel(d, [70, 200, 950, 600], fill=PANEL)
    d.text((100, 226), "Adversarial Telemetry Fault Stress Matrix", fill=MINT, font=font(25, True))
    y = 285
    for lbl, k in (
        ("Clean Holdout Telemetry", "clean_baseline"),
        ("10% Multi-Channel Packet Dropout", "dropout_10pct_telemetry"),
        ("±10% Reactive / PF / CO2 Noise", "noise_10pct_reactive_pf"),
        ("Combined 15% Dropout + ±10% Noise", "combined_15pct_faults"),
    ):
        s1, s3 = st[k]["tier1_actionable"], st[k]["tier3_early_watch"]
        d.text((100, y), lbl, fill=TEXT, font=font(20))
        d.text((535, y), f"T1: {s1['events_detected']}/20 ({s1['alert_precision']*100:.1f}%)", fill=TEAL, font=font(20, True))
        d.text((735, y), f"T3: {s3['events_detected']}/20 ({s3['false_alerts_per_day']:.2f})", fill=MINT, font=font(20, True))
        d.line([(100, y + 40), (920, y + 40)], fill=(25, 44, 54), width=1)
        y += 68
    d.text((100, 550), "Result: 0% recall degradation under simultaneous 15% dropout + ±10% noise!", fill=AMBER, font=font(19, True))

    panel(d, [70, 630, 950, 975], fill=PANEL2, outline=BLUE)
    render_bullets(d, 100, 655, 810, [
        ("Phase 1 (Weeks 1–4) · Shadow Mode", "Run 00_pure_rapidminer_e2e.rmp + live scorer via OPC-UA / MQTT with operator logging."),
        ("Phase 2 (Weeks 5–8) · Advisory + TSC Auto", "Activate Mondrian ACI drift gating, exact Shapley cards, and TSC capacitor staging."),
        ("Phase 3 (Weeks 9–12) · Closed-Loop Microgrid", "Deploy Ratchet-Notch MPC + LFP BESS via Siemens Gridscale X under PLC interlocks."),
    ], title="3-Phase Industrial Pilot Roadmap", title_color=BLUE, gap=14, fs=19)

    panel(d, [985, 200, W - 70, 975], fill=PANEL)
    render_bullets(d, 1015, 228, 800, [
        ("IEDC_Balaharish_Saravanan.zip", "Contains 16-slide editable PPTX, raw UCI dataset, all 9 executed\nRapidMiner .rmp workflows, Python/CUDA source, models & tests."),
        ("Interactive Offline Command Center", "results/command_center.html — zero server required, live replay,\nPure-RM toggle, What-If Digital Twin sliders, BESS SoC & Shapley."),
        ("Printable Executive Brief", "results/EXECUTIVE_REPORT.html — 2-page IEEE/Siemens whitepaper\nready for instant Save-as-PDF review."),
        ("Scientific Honesty & Attribution", "Single-plant 2018 dataset without confidential utility tariffs;\nall tariff numbers clearly labeled parametric sensitivity."),
        ("GitHub Repository (Open Source)", "github.com/balax-24/chronos-steel-siemens-dataquest-2026\n20+ automated pytest checks · MIT + CC BY 4.0."),
    ], title="Complete Submission & Reproducibility", title_color=TEAL, gap=18, fs=19)
    slides.append((
        img,
        "To ensure industrial reliability before any plant pilot, we attacked our pipeline with simultaneous 15 percent multi-channel sensor packet dropout and plus-or-minus 10 percent Gaussian corruption across reactive power, power factor, and carbon telemetry. "
        "Recall suffered zero degradation—holding steady under both clean and corrupted telemetry. "
        "Everything is packaged cleanly inside IEDC Balaharish Saravanan dot zip: our 16-slide editable PowerPoint deck, the real UCI dataset, all nine executed Siemens RapidMiner workflows, full Python and CUDA source code, our offline interactive Command Center, a printable Executive Brief, and an open GitHub repository backed by 20 automated tests. "
        "We also maintain strict scientific honesty about our single-site dataset scope and outline a concrete three-phase rollout onto Siemens Gridscale X. "
        "Thank you for watching our walkthrough for IEDC Summit 2026!"
    ))

    return slides


async def synth(text: str, out_mp3: Path):
    import edge_tts
    comm = edge_tts.Communicate(text, voice=VOICE, rate="-3%")
    await comm.save(str(out_mp3))


def get_dur(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    )
    return float(out.strip())


def main():
    res = Path("results")
    adv = json.loads((res / "advanced_evaluation.json").read_text(encoding="utf-8"))
    q4 = json.loads((res / "quad_paradigm_v4.json").read_text(encoding="utf-8"))
    twin = json.loads((res / "bess_grid_twin.json").read_text(encoding="utf-8"))
    xai = json.loads((res / "counterfactual_xai.json").read_text(encoding="utf-8"))
    prm = json.loads((res / "pure_rapidminer_e2e.json").read_text(encoding="utf-8"))
    rm4 = json.loads((res / "rapidminer_v4_summary.json").read_text(encoding="utf-8"))
    tcn = json.loads((res / "tcn_summary.json").read_text(encoding="utf-8"))
    pat = json.loads((res / "patch_transformer_summary.json").read_text(encoding="utf-8"))
    ver = json.loads((res / "verification_report.json").read_text(encoding="utf-8"))
    aci = json.loads((res / "conformal_aci.json").read_text(encoding="utf-8"))

    tmp = res / "_iedc_vid_tmp"
    tmp.mkdir(exist_ok=True)
    slides = build_slides(adv, q4, twin, xai, prm, rm4, tcn, pat, ver, aci)

    segs = []
    tot_est = 0.0
    for idx, (img, narration) in enumerate(slides, start=1):
        png = tmp / f"s_{idx:02d}.png"
        mp3 = tmp / f"s_{idx:02d}.mp3"
        mp4 = tmp / f"seg_{idx:02d}.mp4"
        img.save(png)
        asyncio.run(synth(narration, mp3))
        dur = get_dur(mp3) + 1.0
        tot_est += dur
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-t", f"{dur:.3f}", "-i", str(png),
                "-i", str(mp3),
                "-c:v", "libx264", "-tune", "stillimage", "-r", "24", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k", "-shortest",
                str(mp4),
            ],
            check=True,
        )
        segs.append(mp4)
        print(f"Rendered chapter {idx:02d}/{len(slides)} ({dur:.1f}s, cumulative {tot_est/60:.2f}m)")

    concat = tmp / "concat.txt"
    concat.write_text("\n".join(f"file '{p.resolve()}'" for p in segs) + "\n", encoding="utf-8")
    out_mp4 = res / "IEDC_Summit_2026_Demo_Video.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat),
            "-c", "copy", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    real_dur = get_dur(out_mp4)
    print(f"Wrote {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB, {real_dur:.1f}s / {real_dur/60:.2f} min)")
    assert 300.0 <= real_dur <= 900.0, f"Video duration {real_dur:.1f}s violates 5-15 min IEDC rule!"


if __name__ == "__main__":
    main()
