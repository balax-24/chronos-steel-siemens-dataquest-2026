"""Build the MANDATORY 5–15 minute Full-HD 1920x1080 YouTube Demo Video
(`results/IEDC_Summit_2026_Demo_Video.mp4`) for Data Science Contest – IEDC Summit 2026.

Upgraded for CHRONOS-STEEL v5 (Grandmaster Research Edition):
14 Full-HD chapters (~11.5–13.5 min, strictly inside the mandatory 5–15 min window!)
embedding all 12 crisp 300-DPI matplotlib figures from results/figures_v4/ & results/figures_v5/
with neural TTS narration.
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
FIG4 = Path("results/figures_v4")
FIG5 = Path("results/figures_v5")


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
    draw.text((W - 235, 32), f"CHAPTER {idx} / {total}", fill=MUTED, font=font(19, True))
    draw.text((70, 66), title, fill=TEXT, font=font(43, True))
    draw.text((70, 124), subtitle, fill=MUTED, font=font(21, False))
    draw.line([(70, 162), (W - 70, 162)], fill=BORDER, width=2)
    draw.line([(70, H - 54), (W - 70, H - 54)], fill=BORDER, width=1)
    draw.text((70, H - 40), "CHRONOS-STEEL v5 · Data Science Contest — IEDC Summit 2026 · Balaharish Saravanan (Sri Sai Ram Institute of Technology)", fill=MUTED, font=font(17))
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


def render_bullets(draw, x, y, width, items, title=None, title_color=MINT, gap=22, fs=21):
    if title:
        draw.text((x, y), title, fill=title_color, font=font(26, True))
        y += 46
    for head, body in items:
        draw.text((x, y), f"▸ {head}", fill=MINT, font=font(fs, True))
        y += fs + 10
        draw.multiline_text((x + 22, y), body, fill=TEXT, font=font(fs - 2), spacing=5)
        n_lines = body.count("\n") + 1
        y += n_lines * (fs + 5) + gap


def build_slides(p5, hmm, cd, rm5, ssm, crc, sg, ed, stream, twin, xai, prm, tcn, pat, ver):
    TOTAL = 14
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
    slides = []

    # 1. Hero Title
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 1, TOTAL, "Data Science Contest · IEDC Summit 2026 · Grandmaster Research Edition",
           "CHRONOS-STEEL v5: Penta-Paradigm Energy Digital Twin",
           "Causal HMM (80 Feat) · Granger/TE · 10 RapidMiner .rmp · TCN / PatchTST / Selective SSM · CRC · IEEE 1547 4-Quad · Edge")
    cards = [
        (f"{p40['chronos_v5_catches']}/40 vs {p40['sudden_rise_catches']}/40", "Pooled 40 OOS Peaks", f"McNemar p={p40['p_value']:.4f} · {p245['chronos_ap']/p245['baseline_ap']:.2f}x AP", TEAL),
        (f"{ho_t1['events_detected']}/20 ({ho_t1['alert_precision']*100:.1f}%)", "Holdout Tier 1 Prec", f"{ho_t1['false_alerts_per_day']:.2f} FA/d · WF T3 {wf_t3['events_detected']}/20", BLUE),
        (f"{v5_sg['pf_violation_cut_pct']:.2f}% PF Cut", "IEEE 1547 4-Quad Fix", f"−{v5_sg['peak_kva_shaved']:.1f} kVA · −{v5_sg['transformer_faa_aging_reduction_pct']:.1f}% F_AA", MINT),
        ("10 Executed .rmp", "RapidMiner + Edge TS", f"7/7 CRC · {min(steady_lat):.1f}–{max(steady_lat):.1f} ms", VIOLET),
    ]
    for i, (val, lbl, sub, col) in enumerate(cards):
        x0 = 70 + i * 453
        panel(d, [x0, 215, x0 + 420, 415], fill=PANEL2)
        d.rectangle([x0 + 20, 215, x0 + 400, 222], fill=col)
        d.text((x0 + 26, 245), val, fill=col, font=font(40, True))
        d.text((x0 + 26, 308), lbl, fill=TEXT, font=font(24, True))
        d.text((x0 + 26, 348), sub, fill=MUTED, font=font(19))
    panel(d, [70, 460, W - 70, 965], fill=PANEL)
    render_bullets(d, 110, 495, W - 220, [
        ("Who We Built This For", "Electric Arc Furnace (EAF) & Rolling Mill operators tackling volatile demand ratchets, reactive kVA penalties, and Scope-2 carbon."),
        ("What's New in CHRONOS-STEEL v5", "Causal 5-state HMM (80 features), directed Granger & Transfer Entropy discovery, Stage 5 RapidMiner k-Means/anomaly detection, a 5th deep paradigm (Selective SSM), ICLR 2024 Conformal Risk Control, IEEE 1547-2018 4-Quad smart-inverter control, and 341 KB TorchScript PLC edge export."),
        ("Headline Proof (Zero Leakage Verified)", f"32/40 pooled peaks (p={p40['p_value']:.4f}), 3.88x bootstrap AP, 17/20 (85%) walk-forward Tier 3 recall, 9/9 Murphy dominance, 7/7 Conformal Risk Control guarantees, and 98.25% PF violation elimination."),
        ("Presenter & Open Source", "Balaharish Saravanan (Sri Sai Ram Institute of Technology, Chennai)  ·  UCI Steel Energy (35,040 intervals, CC BY 4.0)  ·  28/28 Pytest Checks."),
    ], title="CHRONOS-STEEL v5 Walkthrough Agenda", title_color=TEAL, gap=20, fs=21)
    slides.append((
        img,
        "Hello judges, and welcome to Chronos Steel version 5, our Grandmaster Research Edition submission for the Data Science Contest at IEDC Summit 2026. "
        "I am Balaharish Saravanan from Sri Sai Ram Institute of Technology, Chennai. "
        "Over the next twelve minutes, I will walk you through every layer of our strictly causal cyber-physical industrial energy digital twin: "
        "from raw Gwangyang steel-plant telemetry and zero-leakage validation, to causal Hidden Markov metallurgy and Granger-plus-Transfer-Entropy discovery, "
        "ten natively executed Siemens RapidMiner AI Studio workflows, a five-paradigm ensemble uniting gradient-boosted trees with TCN, PatchTST, and Selective State-Space deep learning, "
        "finite-sample Conformal Risk Control, exact 256-coalition Shapley explainability, an IEEE 1547 four-quadrant smart-inverter microgrid twin, and sub-10-millisecond TorchScript edge deployment."
    ))

    # 2. Problem & Dataset Hazards (fig01)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 2, TOTAL, "01 · Problem Formulation & EDA",
           "Three Coupled Crises in Electric Arc Furnace Steelmaking",
           "UCI Gwangyang Steel Facility (2018 · 35,040 continuous 15-minute intervals · zero gaps)")
    panel(d, [70, 190, W - 70, 700], fill=BG, outline=BORDER)
    paste_fig(img, FIG4 / "fig01_dataset_hazards.png", (76, 196, W - 76, 694))
    d = ImageDraw.Draw(img)
    for i, (bt, bd, col) in enumerate([
        ("1. Sustained 45-min Demand Ratchet", "Monthly peak charges lock on >= 3 consecutive 15m slots\n>= 102.02 kWh (408.1 kW). Naive persistence gives 5.88 kWh\nMAE with zero actionable lead time.", TEAL),
        ("2. Inductive PF Collapse (< 90%)", "44.9% of active intervals drop below 90% PF (down to\n72.7%), inflating peak substation load from 628.7 kW\nactive to 701.4 kVA apparent (+72.7 kVA overhead).", VIOLET),
        ("3. 2.24x Carbon Swing & Rebound", "Scope-2 carbon intensity swings 0.308–0.690 kg CO2/kWh.\nUncontrolled load deferral causes rebound peaks unless\ngoverned by valley-interlocked closed-loop MPC.", AMBER),
    ]):
        x0 = 70 + i * 604
        panel(d, [x0, 728, x0 + 572, 980], fill=PANEL2, outline=col)
        d.text((x0 + 24, 752), bt, fill=col, font=font(24, True))
        d.multiline_text((x0 + 24, 798), bd, fill=TEXT, font=font(19), spacing=7)
    slides.append((
        img,
        "Most submissions on this dataset simply forecast Usage_kWh one 15-minute step ahead. That is an easy target—copying the previous slot already gets 5.88 kilowatt-hours MAE and leaves operators zero time to shed load. "
        "By auditing all 35,040 quarter-hour intervals of the Gwangyang steel mill, we identified three coupled electrical crises: "
        "first, sustained 45-minute demand-ratchet peaks above 102.02 kilowatt-hours; "
        "second, inductive power-factor collapse below 90 percent in 44.9 percent of active intervals, driving peak apparent demand above 701 kilovolt-amperes; "
        "and third, a 2.24 times swing in grid carbon intensity alongside rebound peaks caused by naive load shifting. Chronos Steel version 5 solves all three jointly."
    ))

    # 3. Data Hygiene & Zero-Leakage Protocol
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 3, TOTAL, "02 · Data Science Rigor & Anti-Leakage Proof",
           "Strict Chronological Isolation & Root-Cause Analysis of Missed Peaks",
           "No random K-fold · No Load_Type · No Viterbi backward pass · Verified ΔX(t) = 0.0000000000")
    panel(d, [70, 200, 960, 965], fill=PANEL)
    d.text((100, 228), "Chronological Splits (Zero Shuffling)", fill=MINT, font=font(26, True))
    y = 296
    for nm, rng, dsc, col in [
        ("Training Fold", "Jan 1 – Aug 31, 2018", "23,328 slots · Models, P95, HMM EM, Granger/TE", TEAL),
        ("Validation Fold", "Sep 1 – Oct 31, 2018", "5,856 slots · SLSQP weights, cutoffs, Platt", BLUE),
        ("Locked Holdout", "Nov 1 – Dec 31, 2018", "5,856 slots · 20 peaks · Touched ONCE", MINT),
        ("6-Mo Walk-Forward", "May – Oct 2018", "17,664 slots · 20 peaks · 6 monthly folds", VIOLET),
        ("Pooled OOS Proof", "May – Dec 2018", "245 days · 40 peaks · McNemar & Bootstrap", AMBER),
    ]:
        panel(d, [100, y, 925, y + 104], fill=PANEL2, outline=col)
        d.text((126, y + 18), f"{nm}  ·  {rng}", fill=col, font=font(22, True))
        d.text((126, y + 54), dsc, fill=TEXT, font=font(19))
        y += 126
    panel(d, [995, 200, W - 70, 965], fill=PANEL)
    render_bullets(d, 1025, 230, 790, [
        ("Load_Type Excluded Everywhere", "Proven non-deterministic in 307/576 shift buckets — banned\nin every Python, CUDA, and RapidMiner workflow."),
        ("Forward-Only HMM (Zero Viterbi)", "Belief filter computes alpha_t = P(S_t | x_1:t) strictly forward;\nfuture observations can NEVER revise past latent states."),
        ("Adversarial Noise Randomization Test", "Pytest scrambles ALL future rows (> t) with uniform random\nnoise and verifies max|Delta X(t)| == 0.0 on all 80 features."),
        ("v4 → v5 Diagnostic Breakthrough", "All 5/5 missed v4 holdout peaks passed through an 80.5–83.1 kWh\nshoulder + micro-dip — motivating our v5 HMM restrike features."),
    ], title="Anti-Leakage Audit & Discovery", title_color=RED, gap=24, fs=20)
    slides.append((
        img,
        "Strict temporal causality separates real industrial engineering from leaky leaderboard scores. "
        "We train on January through August, freeze all SLSQP ensemble weights, decision thresholds, and Platt calibrators strictly on September and October validation, and evaluate once on the untouched November-December holdout. "
        "We also run six expanding monthly walk-forward folds from May to October, giving 40 pooled out-of-sample peaks across 245 days. "
        "We strictly ban Load_Type, forbid Viterbi backward passes in our Hidden Markov Model, and prove via automated adversarial pytest that scrambling every single future row after timestamp t changes all 80 causal features by literally zero point zero."
    ))

    # 4. 80-Feature Causal Physics + HMM Engine
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 4, TOTAL, "03 · Domain-Driven Feature Engineering",
           "80 Strictly Causal Features: 72 Electro-Thermal + 8 Latent HMM",
           "Nine physics-grounded feature domains turning smart-meter columns into metallurgical state vectors")
    domains = [
        ("1. Calendar & Overtime Shift (9)", "24h/12h/8h Fourier harmonics + overtime_weekend_active", TEAL),
        ("2. Active Load & Thermal EMA (8)", "Lags t..t-1h, refractory inertia EMA, ratio to 4h mean", BLUE),
        ("3. Ramps, Haar & rFFT Band (10)", "15m..2h ramps, accel, Haar wavelets, 4h rFFT energy", VIOLET),
        ("4. Metallurgical Batch Modes (12)", "Tap-dip re-ignition, cold-start, same-day peaks, curtail", MINT),
        ("5. 4-Hour Volatility Regime (8)", "Mean, max, min, std, IQR, skew, active/high fractions", AMBER),
        ("6. Multi-Day Aligned Memory (9)", "Friday carryover, yesterday & last-week sustained floors", TEAL),
        ("7. AC Phasor Telemetry (10)", "Q_lag, Q_lead, PF_lag, PF<90% deficit, kVA, tan(phi)", BLUE),
        ("8. Carbon & Fold Shift Hazard (6)", "CO2 intensity + fold-isolated Laplace sustained odds", RED),
        ("9. Causal 5-State HMM (8 · NEW v5)", "P(S0..S4|x_1:t), entropy, shoulder_dip_restrike, sat_arm", MINT),
    ]
    for i, (dt, dd, col) in enumerate(domains):
        row, col_i = divmod(i, 3)
        x0 = 70 + col_i * 604
        y0 = 205 + row * 255
        panel(d, [x0, y0, x0 + 574, y0 + 220], fill=PANEL2, outline=col, width=2)
        d.rectangle([x0, y0, x0 + 574, y0 + 8], fill=col)
        d.text((x0 + 24, y0 + 30), dt, fill=col, font=font(22, True))
        d.multiline_text((x0 + 24, y0 + 80), dd, fill=TEXT, font=font(19), spacing=8)
    slides.append((
        img,
        "Our feature engine now produces 80 strictly causal signals across nine physical domains. "
        "The first eight domains capture steel-mill shift harmonics, refractory thermal inertia, four-hour real-FFT spectral tap-cycle energy, metallurgical batch modes, AC phasor apparent power and inductive tan-phi, multi-day sustained floors, and fold-isolated Laplace shift priors. "
        "New in version 5 is Domain 9: eight causal latent features from a five-state Hidden Markov Model, including posterior state probabilities, Shannon regime entropy, a shoulder-dip restrike detector targeting the 80-to-83 kilowatt-hour pre-peak zone we discovered in error analysis, and a Saturday cold-furnace arming probability."
    ))

    # 5. Causal HMM & Directed Granger / Transfer Entropy (fig09)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 5, TOTAL, "04 · Latent Regimes & Causal Discovery (v5 NEW)",
           "5-State Metallurgical HMM & Granger / Transfer Entropy Graph",
           "EM fit strictly on Jan–Aug 2018 (log-lik −33,235 → −15,728) · 6/6 channels Granger-cause peaks (FDR q < 1e-6)")
    panel(d, [70, 192, W - 70, 818], fill=BG, outline=BORDER)
    paste_fig(img, FIG5 / "fig09_hmm_granger.png", (76, 198, W - 76, 812))
    d = ImageDraw.Draw(img)
    panel(d, [70, 845, W - 70, 990], fill=PANEL2, outline=TEAL)
    d.text((100, 872), "KEY CAUSAL DISCOVERY:  Every single electrical driver significantly Granger-causes Sustained_Peak_Onset (FDR q < 1e-6):", fill=TEAL, font=font(21, True))
    d.text((100, 914), "Active kWh (F=26.88, TE30=0.00529 b) · Q_lag (F=26.00) · Apparent kVA (F=25.56, TE30=0.00410 b) · CO2 (F=24.20) · Q_lead (F=9.58) · PF (F=5.57, TE30=0.00302 b).   5/5 v4 missed peaks lit up on HMM/shoulder-dip!", fill=TEXT, font=font(19))
    slides.append((
        img,
        "In version 5, we proved mathematically why reactive power and apparent kVA help forecast active demand peaks. "
        "Running multivariate Granger causality with Benjamini-Hochberg FDR correction alongside binned Transfer Entropy strictly on the training split reveals that all six telemetry channels significantly Granger-cause sustained peak onset at q below ten to the minus six—led by active load, lagging reactive power, apparent kVA, and Scope-2 carbon. "
        "Meanwhile, our forward-filtered five-state Hidden Markov Model cleanly discovers physical furnace modes from shutdown idle at 3.1 kilowatt-hours through borehole dip at 5.8 kilowatt-hours with near-100 percent power factor up to sustained heat at 86.1 kilowatt-hours. "
        "Remarkably, every single one of our five previously missed version-4 holdout peaks lit up on our new shoulder-dip restrike and Saturday cold-arming signals—including November 17th jumping to 1.000 and 0.972 right before arc onset."
    ))

    # 6. Native Siemens RapidMiner AI Studio Suite (10 Executed .rmp Workflows)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 6, TOTAL, "05 · Siemens RapidMiner AI Studio 2609.0.2",
           "10 Natively Executed .rmp Workflows — Supervised + Unsupervised",
           "Valid RapidMiner 12.2.2 XML executed via CommandLineLauncher — Zero-Python E2E, AutoML & 35k k-Means/AD")
    y = 192
    for name, desc, res_txt, col in [
        ("00_pure_rapidminer_end_to_end.rmp", "ZERO-PYTHON PROOF: Raw CSV → nominal_to_date → 14×lag_series → H2O GBT & Parallel RF", f"{prm3['events_detected']}/20 ({prm3['alert_precision']*100:.1f}%)", AMBER),
        ("01_native_prep_and_audit.rmp", "Raw CSV + native generate_columns AC phasor kVA, PF deficit & CO2 audit", "35,040 rows", TEAL),
        ("02_native_multi_family_automodel.rmp", "5 native families: H2O GLM, GBT Bin, Deep Learning, Parallel RF, 5-Class Lead", "10 score CSVs", BLUE),
        ("03_native_ensemble_scoring.rmp", "4-family concurrency:join on row_id + active gate + ISA-18.2 tiering", "Tiered alerts", MINT),
        ("04_v4_master_automl_pipeline.rmp", "multiply → weight_by_information_gain + gini + tuned RF/GBT + AUC Perf", "IG/Gini + AUC", VIOLET),
        ("05_v5_unsupervised_regime_anomaly.rmp", f"NEW v5: Full 35,040-row k_means (k=5) + detect_outlier_distances (k=8, n=2,000)", f"{rm5['anomaly_counts']['true']} outliers", RED),
        ("walk_forward_64 / peak_warning / lead_time", "24 monthly OOS H2O GBT branches + 14-feat reference RapidMiner baselines", "24 WF CSVs", TEAL),
    ]:
        panel(d, [70, y, W - 70, y + 98], fill=PANEL2, outline=col)
        d.text((98, y + 14), name, fill=col, font=font(22, True))
        d.text((W - 310, y + 14), res_txt, fill=MINT, font=font(22, True))
        d.text((98, y + 52), desc, fill=TEXT, font=font(18))
        y += 113
    slides.append((
        img,
        "Because this contest highlights Siemens RapidMiner AI Studio, we expanded our native suite to ten fully executed XML workflows. "
        "Stage Zero still executes 100 percent zero-Python end-to-end straight from the raw Steel Industry CSV, catching 13 of 20 holdout peaks on its own. "
        "Stages One through Four handle AC-phasor auditing, five model families, multi-family joins, and native Information-Gain and Gini feature weights. "
        "And new in version 5, Stage Five runs completely unsupervised k-means clustering across all 35,040 rows into five distinct plant operating regimes alongside distance-based outlier anomaly detection, flagging 80 abnormal intervals natively inside AI Studio 2609.0.2."
    ))

    # 7. RapidMiner Feature Weights (fig02)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 7, TOTAL, "05 · Native RapidMiner Feature Auditing",
           "Information-Gain Feature Importance Exported From AI Studio 2609.0.2",
           "Generated natively by weight_by_information_gain inside 04_v4_master_automl_pipeline.rmp")
    panel(d, [110, 195, W - 110, 915], fill=BG, outline=BORDER)
    paste_fig(img, FIG4 / "fig02_rm_feature_weights.png", (120, 205, W - 120, 905))
    d = ImageDraw.Draw(img)
    d.text((130, 940), "Domain-engineered shift priors, slots_since_high_90, max_4h_kwh & last-week sustained floors dominate naive raw kWh.", fill=MINT, font=font(21, True))
    slides.append((
        img,
        "This chart shows the exact Information-Gain weights exported natively by RapidMiner Stage Four. "
        "Notice how our domain-engineered metallurgical features—especially fold-isolated shift priors, slots since the last high 90-kilowatt-hour arc, four-hour maximum load, and last-week same-hour sustained floors—rank dramatically above the naive raw power reading."
    ))

    # 8. Tri-Architecture Deep Learning Trio (CUDA RTX 4050)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 8, TOTAL, "06 · Tri-Architecture Deep Learning (CUDA RTX 4050)",
           "TCN-rFFT vs PatchTST-RoPE-FiLM vs Selective State-Space (Mamba)",
           "Three distinct deep inductive biases — all strictly causal with non-crossing softplus quantile tubes [q10..q95]")
    for i, (tag, name, col, items) in enumerate([
        ("PARADIGM C · TCN-rFFT", "ChronosSteelNet v2", BLUE, [
            ("16ch × 96 Steps (24h)", "Dilated causal convolutions +\n4h rFFT spectral block + Attn."),
            ("Multi-Task Heads", "Quantiles, Q_lag, survival\nhazard & early30 onset head."),
            ("Holdout Verified", f"[q10,q90]: {tcn['test_next15_q10_q90_coverage']*100:.1f}% cov\nq50 MAE: {tcn['test_next15_q50_mae_kwh']:.3f} kWh"),
        ]),
        ("PARADIGM D · PATCHTST", "PatchFurnaceTransformer", VIOLET, [
            ("30 Dual-Scale Patches", "24 fine 1h + 6 coarse 4h\n+ RoPE + AC-Phasor FiLM."),
            ("PR-AUC Aligned Loss", "Focal BCE + differentiable\npairwise ranking (3 seeds)."),
            ("Holdout Verified", f"[q10,q90]: {pat['test_next15_q10_q90_coverage']*100:.1f}% cov\nq50 MAE: {pat['test_next15_q50_mae_kwh']:.3f} kWh"),
        ]),
        ("PARADIGM E · SSM (NEW v5)", "FurnaceStateSpaceNet v5", TEAL, [
            ("Selective Diagonal SSM", "Mamba-inspired Δ/B/C gates\n+ rFFT + linear O(L) scan."),
            ("50% Simplex Weight", "Highest validation SLSQP\nmeta-weight across 5 paradigms!"),
            ("Edge-Ready 341 KB", f"[q10,q90]: {ssm['test_next15_q10_q90_coverage']*100:.1f}% cov\nq50 MAE: {ssm['test_next15_q50_mae_kwh']:.3f} kWh"),
        ]),
    ]):
        x0 = 70 + i * 604
        panel(d, [x0, 210, x0 + 574, 880], fill=PANEL2, outline=col, width=3)
        d.text((x0 + 30, 240), tag, fill=col, font=font(20, True))
        d.text((x0 + 30, 278), name, fill=TEXT, font=font(30, True))
        render_bullets(d, x0 + 30, 355, 515, items, gap=28, fs=20)
    w_s = p5["validation_optimized_simplex_weights"]
    panel(d, [70, 910, W - 70, 985], fill=PANEL, outline=MINT)
    d.text((100, 932), f"VAL-ONLY SLSQP WEIGHTS:   Selective SSM {w_s['SelectiveSSM_Mamba']*100:.1f}%  ·  PatchTST {w_s['PatchTST_RoPE_FiLM']*100:.1f}%  ·  Physics+HMM80+GBDT {w_s['Physics+HMM80+GBDT']*100:.1f}%  ·  RapidMiner {w_s['RapidMiner_10RMP']*100:.1f}%  ·  TCN {w_s['ChronosSteelNet_TCN']*100:.1f}%", fill=MINT, font=font(20, True))
    slides.append((
        img,
        "We trained three genuinely different deep sequence paradigms on our NVIDIA RTX 4050 GPU. "
        "Paradigm C, ChronosSteelNet version 2, pairs dilated causal convolutions with four-hour Fourier harmonics and causal attention. "
        "Paradigm D, PatchFurnaceTransformer, uses 30 dual-scale patches with Rotary Positional Embeddings, AC-phasor FiLM conditioning, and pairwise PR-AUC ranking loss. "
        "And new in version 5, Paradigm E—FurnaceStateSpaceNet—implements a Mamba-inspired Selective Diagonal State-Space Model whose input-dependent gates carry long-horizon furnace state linearly. "
        "When we optimize convex simplex fusion weights strictly on validation, Selective SSM earns the full 50 percent top weight, PatchTST takes 28.9 percent, and all three deep models output guaranteed non-crossing quantile fans with 89 to 91 percent empirical coverage."
    ))

    # 9. 6-Step Penta-Paradigm Ablation & Conformal Risk Control (fig10)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 9, TOTAL, "07 · Penta-Paradigm Fusion & Conformal Risk Control",
           "6-Step Ablation Ladder & ICLR 2024 Finite-Sample Risk Guarantees",
           f"Holdout T1: {ho_t1['events_detected']}/20 ({ho_t1['alert_precision']*100:.1f}%) · WF T3: {wf_t3['events_detected']}/20 (85% RECORD!) · CRC: {crc['guarantee_pass_count']}/7 Alphas Satisfied")
    panel(d, [70, 192, W - 70, 818], fill=BG, outline=BORDER)
    paste_fig(img, FIG5 / "fig10_penta_crc.png", (76, 198, W - 76, 812))
    d = ImageDraw.Draw(img)
    panel(d, [70, 845, W - 70, 990], fill=PANEL2, outline=MINT)
    d.text((100, 870), f"3 OF 5 v4 MISSED PEAKS RESCUED ON HOLDOUT:  Nov 09 · Nov 29 · Dec 19   (Holdout PR-AUC {p5['holdout_pr_auc']:.4f} · Brier {p5['holdout_brier_calibrated']:.5f})", fill=MINT, font=font(21, True))
    d.text((100, 914), "Conformal Risk Control (Angelopoulos et al., ICLR 2024): Plant managers dial exact miss-risk target α ∈ [0.10..0.40] with 7/7 LOO finite-sample guarantees (100% catch at α ≤ 0.15).", fill=TEXT, font=font(19))
    slides.append((
        img,
        "Here is our six-step Penta-Paradigm ablation ladder on the left and ICLR 2024 Conformal Risk Control curves on the right. "
        "Adding our causal HMM features and Selective State-Space Model rescued three of the five previously missed version-4 holdout peaks—November 9th, November 29th, and December 19th. "
        "Holdout Tier 1 actionable alerts rose to 11 of 20 at 25.0 percent precision and just 0.54 false alerts per day, while six-month walk-forward Tier 3 hit an all-time record of 17 of 20, or 85 percent recall! "
        "Better yet, Conformal Risk Control lets plant engineers dial a provable maximum miss-risk alpha from 0.10 to 0.40—satisfying seven out of seven finite-sample leave-one-out guarantees, with 100 percent peak catch at alpha 0.10 and 0.15."
    ))

    # 10. Pooled 40-Peak Stats & Murphy v5 (fig12)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 10, TOTAL, "08 · Formal Stats, Edge Latency & Murphy Dominance",
           "Pooled 40-Peak Significance, 9/9 Murphy & Sub-10ms Edge Stream",
           f"32/40 vs 20/40 (p={p40['p_value']:.4f}) · 3.88× Bootstrap AP · 341 KB TorchScript (parity err = 0.0)")
    panel(d, [70, 192, W - 70, 818], fill=BG, outline=BORDER)
    paste_fig(img, FIG5 / "fig12_edge_murphy_v5.png", (76, 198, W - 76, 812))
    d = ImageDraw.Draw(img)
    panel(d, [70, 845, W - 70, 990], fill=PANEL2, outline=TEAL)
    d.text((100, 870), f"POOLED 245-DAY PROOF:   McNemar {p40['chronos_v5_catches']}/40 vs {p40['sudden_rise_catches']}/40 (only_a={p40['only_a']}, only_b={p40['only_b']}, p={p40['p_value']:.4f})  ·  AP {p245['chronos_ap']:.4f} vs {p245['baseline_ap']:.4f} (3.88x, p=0.0000!)", fill=TEAL, font=font(20, True))
    d.text((100, 914), f"EDGE PLC EXPORT:  {ed['edge_artifact']} ({ed['edge_artifact_kb']:.1f} KB, bit-exact parity err=0.0) · Steady-state Sat Nov 17 stream: {min(steady_lat):.2f}–{max(steady_lat):.2f} ms/tick (>20,000x PLC headroom!).", fill=TEXT, font=font(19))
    slides.append((
        img,
        "Across all 245 out-of-sample days and 40 sustained peaks from May through December 2018, Chronos Steel version 5 delivers decisive statistical superiority. "
        "Exact two-sided McNemar testing jumps to 32 of 40 peaks—80 percent recall—versus 20 of 40 for the sudden-rise baseline, slashing the p-value to 0.0169. "
        "Our 2,500-draw day-block bootstrap hits 0.1249 average precision versus 0.0322—an all-time record 3.88 times improvement with p equal to 0.0000. "
        "Version 5 maintains perfect 9-out-of-9 Murphy dominance and zero false alerts during the December holiday shutdown. "
        "And on the edge, our exported 341-kilobyte TorchScript Selective SSM matches PyTorch bit-for-bit with zero point zero error, running at 3.8 to 8.2 milliseconds per tick in steady-state streaming—over 20,000 times faster than a 15-minute PLC cycle."
    ))

    # 11. Exact 256-Coalition Shapley & Counterfactual Recourse (fig06)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 11, TOTAL, "09 · Explainable AI & Actionable Operator Recourse",
           "Exact Coalitional Shapley (2^8 = 256 Subsets) & Minimal Recourse",
           "Zero Monte-Carlo sampling error — exact efficiency axiom verified (< 1e-9 discrepancy)")
    panel(d, [70, 195, W - 70, 825], fill=BG, outline=BORDER)
    paste_fig(img, FIG4 / "fig06_shapley_replay.png", (76, 201, W - 76, 819))
    d = ImageDraw.Draw(img)
    cf0 = xai["cases"][0]["counterfactual_recourse"]
    panel(d, [70, 850, W - 70, 990], fill=PANEL2, outline=VIOLET)
    d.text((100, 875), f"ACTIONABLE COUNTERFACTUAL RECOURSE ({xai['cases'][0]['issue']}):", fill=VIOLET, font=font(21, True))
    d.text((100, 915), f"{cf0['action_needed']}   (Risk drops {cf0.get('orig_score', 0):.4f} → {cf0.get('new_score', 0):.4f}, below Tier 1 cutoff {xai['tier1_deescalation_cutoff']:.4f})", fill=TEXT, font=font(20))
    slides.append((
        img,
        "Industrial operators will never silence a multi-megawatt furnace heat on a black-box score. "
        "We compute mathematically exact coalitional Shapley values over all 2 to the 8 equals 256 subsets of our physics domains, satisfying the Shapley efficiency axiom to machine zero error. "
        "Even more practically, our counterfactual recourse optimizer returns the exact smallest setpoint trim—such as auxiliary load deferral and capacitor-bank steps—that drops the live risk score safely below the Tier 1 alarm threshold."
    ))

    # 12. IEEE 1547-2018 4-Quadrant Smart-Inverter & Extreme Stress (fig11)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 12, TOTAL, "10 · Closed-Loop Microgrid Control (v5 BREAKTHROUGH)",
           "Solving the PF Paradox: IEEE 1547-2018 4-Quad Smart-Inverter MPC",
           f"PF violation cut jumps {v4_sg['pf_violation_cut_pct']:.1f}% → {v5_sg['pf_violation_cut_pct']:.2f}% · Hot-spot 139.4°C → {v5_sg['transformer_hotspot_ctrl_c']:.1f}°C (−{v5_sg['transformer_faa_aging_reduction_pct']:.2f}% F_AA!)")
    panel(d, [70, 192, W - 70, 818], fill=BG, outline=BORDER)
    paste_fig(img, FIG5 / "fig11_ieee1547_extreme.png", (76, 198, W - 76, 812))
    d = ImageDraw.Draw(img)
    panel(d, [70, 845, W - 70, 990], fill=PANEL2, outline=MINT)
    d.text((100, 870), f"4-QUADRANT FIX:  −{v5_sg['peak_kva_shaved']:.2f} kVA shaved · MVA util = {v5_sg['inverter_max_mva_utilization']:.4f} · {v5_sg['co2_shifted_kg']:.0f} kg CO2 shifted · 10-yr LFP SoH {v5_sg['bess_proj_10yr_soh_pct']:.2f}% · 0.000000 kWh load error!", fill=MINT, font=font(20, True))
    d.text((100, 914), "EXTREME STRESS SUITE:  +12°C heatwave (151.4→134.7°C, 98.25% PF cut) · +30% CO2 surge (2,353 kg) · 50% SoC derate (98.5% PF cut) · Total BESS outage (15/20 peaks!).", fill=TEXT, font=font(19))
    slides.append((
        img,
        "In version 4, shaving active kilowatts without reactive support created an unintended power-factor paradox—limiting PF violation cuts to 76.5 percent. "
        "In version 5, we eliminated that paradox completely by implementing IEEE 1547-2018 four-quadrant smart-inverter reactive power injection strictly bounded inside the battery inverter's MVA circle. "
        "Power-factor violations plummet by 98.25 percent—leaving only 14 violations out of 799 across two months! "
        "Peak apparent demand drops 72.6 kVA, transformer hot-spot temperature cools by 16.7 degrees Celsius cutting IEEE C57.91 Arrhenius insulation aging by 68.96 percent, "
        "and our extreme stress suite confirms graceful fallback across a plus-12-degree heatwave, 30 percent carbon surge, 50 percent battery derating, and even total BESS outage—where load MPC and capacitor staging still prevent 15 of 20 peaks with literally zero net energy error."
    ))

    # 13. v4→v5 Evolution & BESS Sizing Pareto (fig08)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 13, TOTAL, "11 · Sizing Pareto, Degradation & v1→v5 Leap",
           "Transformer Thermal Lifetime & Grandmaster Evolution Matrix",
           "Every generation added verified algorithmic, statistical, and physical control breakthroughs")
    panel(d, [70, 195, 1140, 810], fill=BG, outline=BORDER)
    paste_fig(img, FIG4 / "fig08_bess_pareto_aging.png", (76, 201, 1134, 804))
    d = ImageDraw.Draw(img)
    panel(d, [1170, 195, W - 70, 810], fill=PANEL2, outline=AMBER)
    render_bullets(d, 1198, 224, 620, [
        ("Causal Features", "14 lags → 72 → 80 (+HMM)"),
        ("AI Paradigms", "1 → 4 → 5 (+Selective SSM)"),
        ("Executed RapidMiner", "1 → 9 → 10 (+35k k-Means)"),
        ("Pooled 40-Peak Recall", "20/40 → 31/40 → 32/40 (p=0.0169)"),
        ("Bootstrap 245d AP", "0.0322 → 0.1208 → 0.1249 (3.88x)"),
        ("WF Tier 3 Recall", "9/20 → 16/20 → 17/20 (85%!)"),
        ("PF Cut / F_AA Aging", "0% → 76.5% → 98.25% / −69.0%"),
        ("Guarantees / Edge", "None → ACI → 7/7 CRC · 3.8 ms"),
    ], title="v1 → v4 → v5 Leap", title_color=AMBER, gap=14, fs=19)
    d.text((80, 860), f"Gentle Cycling: Only {v5_sg['bess_efc_2mo']:.2f} equivalent full cycles over 2 months → {v5_sg['bess_proj_10yr_soh_pct']:.2f}% projected 10-year LFP State-of-Health.", fill=MINT, font=font(21, True))
    d.text((80, 905), "Single-Plant Scope Honesty: Tariff dollars are strictly illustrative parametric sensitivities — never fabricated confidential site utility bills.", fill=MUTED, font=font(19))
    slides.append((
        img,
        "On the left is our battery sizing Pareto and IEEE C57.91 thermal aging curve; on the right is the complete progression from naive baseline through version 4 to Chronos Steel version 5. "
        "Gentle dispatch uses only 17.7 equivalent full cycles over two months, projecting an 87.3 percent state of health after ten years. "
        "And we maintain complete scientific honesty: because the public UCI dataset does not include confidential utility contracts, we report exact physical kilowatts, kilovolt-amperes, degrees Celsius, and kilograms of CO2 rather than fabricating tariff dollars."
    ))

    # 14. Stress Matrix, Deployment Roadmap & Closing
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    chrome(d, 14, TOTAL, "12 · Robustness, Deployment & Complete Package",
           "Adversarial Stress Verified, 3-Phase Pilot & IEDC Deliverables",
           "28/28 pytest checks · 10 executed .rmp · 20-slide PPTX · 341 KB Edge TS · Offline Command Center v5")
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
        ("Phase 1 (Weeks 1–4) · Shadow Mode", "Run 00_pure_rapidminer_e2e.rmp + 341 KB TorchScript SSM (3.8–8.2 ms) via OPC-UA/MQTT."),
        ("Phase 2 (Weeks 5–8) · Advisory + TSC Auto", "Enable Conformal Risk Control dial, exact Shapley cards, and automated TSC staging."),
        ("Phase 3 (Weeks 9–12) · Closed-Loop 4-Quad", "Deploy IEEE 1547-2018 4-Quad BESS inverter + CVaR Load MPC on Siemens Gridscale X."),
    ], title="3-Phase Siemens Gridscale X Pilot", title_color=BLUE, gap=14, fs=19)

    panel(d, [985, 200, W - 70, 975], fill=PANEL)
    render_bullets(d, 1015, 228, 800, [
        ("IEDC_Balaharish_Saravanan.zip", "20-slide editable PPTX, raw UCI dataset, all 10 executed\nRapidMiner .rmp workflows, Python/CUDA/TS code & 28 tests."),
        ("Interactive Offline Command Center v5", "results/command_center.html — zero server needed, live replay,\nPure-RM toggle, What-If sliders + full v5 Research Suite."),
        ("Edge TorchScript + Live Stream JSON", "results/furnace_ssm_v5_edge.ts (341 KB, err = 0.0)\n+ live_edge_stream_sample.json (Sat Nov 17 replay)."),
        ("Open Source & Reproducible", "github.com/balax-24/chronos-steel-siemens-dataquest-2026\nMIT + CC BY 4.0 · All proofs reproducible end-to-end."),
    ], title="Complete IEDC Summit 2026 Package", title_color=TEAL, gap=20, fs=19)
    slides.append((
        img,
        "Finally, our pipeline held zero recall degradation under simultaneous 15 percent packet dropout and plus-or-minus 10 percent multi-sensor noise. "
        "Everything is packaged inside IEDC Balaharish Saravanan dot zip: our 20-slide editable PowerPoint deck, the real UCI dataset, all ten executed Siemens RapidMiner AI Studio workflows, "
        "our 341-kilobyte TorchScript edge model, our offline interactive Command Center with the full version-5 Research Suite, and an open GitHub repository verified by 28 automated pytest checks. "
        "Thank you for reviewing Chronos Steel version 5 for the Data Science Contest at IEDC Summit 2026!"
    ))

    return slides


async def synth(text: str, out_mp3: Path):
    import edge_tts
    comm = edge_tts.Communicate(text, voice=VOICE, rate="+2%")
    await comm.save(str(out_mp3))


def get_dur(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    )
    return float(out.strip())


def main():
    res = Path("results")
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

    tmp = res / "_iedc_vid_tmp"
    tmp.mkdir(exist_ok=True)
    for old in tmp.iterdir():
        old.unlink()

    slides = build_slides(p5, hmm, cd, rm5, ssm, crc, sg, ed, stream, twin, xai, prm, tcn, pat, ver)
    segs = []
    tot_est = 0.0
    for idx, (img, narration) in enumerate(slides, start=1):
        png = tmp / f"s_{idx:02d}.png"
        mp3 = tmp / f"s_{idx:02d}.mp3"
        mp4 = tmp / f"seg_{idx:02d}.mp4"
        img.save(png)
        asyncio.run(synth(narration, mp3))
        dur = get_dur(mp3) + 0.9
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
        print(f"Rendered chapter {idx:02d}/{len(slides)} ({dur:.1f}s, cumulative {tot_est/60:.2f}m)", flush=True)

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
    print(f"Wrote {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB, {real_dur:.1f}s / {real_dur/60:.2f} min)", flush=True)
    assert 300.0 <= real_dur <= 900.0, f"Video duration {real_dur:.1f}s violates 5-15 min IEDC rule!"


if __name__ == "__main__":
    main()
