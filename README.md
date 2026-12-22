# CHRONOS-STEEL v4: Quad-Paradigm Peak-Load, Power-Factor & Carbon Digital Twin

[![IEDC Summit 2026](https://img.shields.io/badge/IEDC%20Summit-2026%20Data%20Science%20Contest-009999?style=for-the-badge)](SUBMISSION_CHECKLIST_IEDC_2026.md)
[![RapidMiner AI Studio](https://img.shields.io/badge/RapidMiner%20AI%20Studio-2609.0.2%20(9%20Executed%20RMPs)-FF6B00?style=for-the-badge)](rapidminer/native_suite/)
[![Pytest Verified](https://img.shields.io/badge/Pytest-20%2F20%20PASSED-2ea44f?style=for-the-badge)](tests/test_peak_warning.py)
[![Murphy Dominance](https://img.shields.io/badge/Murphy%20Dominance-9%2F9%20(100%25)-00c4a7?style=for-the-badge)](results/quad_paradigm_v4.json)
[![Zero Leakage](https://img.shields.io/badge/Future%20Leakage-%CE%94%20%3D%200.0000000000-007f73?style=for-the-badge)](tests/test_peak_warning.py)
[![License: MIT](https://img.shields.io/badge/License-MIT%20%2B%20CC%20BY%204.0-blue?style=for-the-badge)](LICENSE)

> **Key Deliverables (IEDC Summit 2026 Edition):**  
> • **Editable 16-Slide PowerPoint Deck:** [`CHRONOS_STEEL_v4_IEDC_Summit_2026.pptx`](CHRONOS_STEEL_v4_IEDC_Summit_2026.pptx)  
> • **Offline Interactive Command Center:** [`results/command_center.html`](results/command_center.html) · [Live GitHub Pages](https://balax-24.github.io/chronos-steel-siemens-dataquest-2026/results/command_center.html)  
> • **Printable 2-Page Executive Brief:** [`results/EXECUTIVE_REPORT.html`](results/EXECUTIVE_REPORT.html) · [Live GitHub Pages](https://balax-24.github.io/chronos-steel-siemens-dataquest-2026/results/EXECUTIVE_REPORT.html)  
> • **Submission Form Cheatsheet:** [`SUBMISSION_CHECKLIST_IEDC_2026.md`](SUBMISSION_CHECKLIST_IEDC_2026.md)  

**CHRONOS-STEEL v4** solves the three-way coupled electrical crisis of an Electric Arc Furnace (EAF) & Rolling Mill facility (`data/Steel_industry_data.csv`, 35,040 continuous 15-minute intervals from Gwangyang, South Korea):
1. **Pre-Threshold Sustained Active Demand-Ratchet Peaks ($\ge 45\text{ min}$ at $\ge 102.02\text{ kWh}$ / $408.1\text{ kW}$)** — 15–60 min early warning before crossing threshold.
2. **Inductive Power-Factor Collapse & Transformer Overload ($\text{PF}_{\text{lag}} < 90\%$ in 44.9% of active intervals)** — inflating peak substation load to `701.38 kVA` (`+72.7 kVA` overhead).
3. **Variable Scope-2 Carbon Surges (`2.24×` spread) & Rebound-Safe Control** — solved via a **Coupled Microgrid Digital Twin** (`50 kW / 100 kWh` LFP BESS + Ratchet-Notch Load-Deferral MPC + `120 kVAr` TSC Capacitor Bank + IEEE C57.91 Arrhenius transformer aging).

---

## Quad-Paradigm Architecture

```mermaid
flowchart LR
    RAW["Raw 15-Min Steel Telemetry\n(35,040 Intervals · Gwangyang)"] --> PURE["00_pure_rapidminer_end_to_end.rmp\n100% Zero-Python Native RM E2E\n13/20 Holdout (15.7% · 1.15 FA/d)"]
    RAW --> PHYS["72-Feature Causal Physics Engine\n(EAF Tap-Dip · 4h rFFT · AC Phasor\nOvertime-Wknd · Zero Leakage Δ=0)"]
    PHYS --> ZOO["Paradigm 1: Tabular & Bayes Zoo\nHGBT + XGBoost 3.5 + LightGBM 4.7\n+ ExtraTrees + RF + LR"]
    PHYS --> RM["Paradigm 2: Siemens RapidMiner\nStages 00–04 + 24-Branch WF\n(IG/Gini Weights · RF 15/20 Suite!)"]
    RAW --> TCN["Paradigm 3: ChronosSteelNet v2\n(CUDA Dilated TCN + rFFT + Attn\n89.5% Non-Crossing Coverage)"]
    RAW --> PAT["Paradigm 4: PatchFurnaceTransformer v4\n(CUDA Multi-Res PatchTST + RoPE\n+ AC-Phasor FiLM + Focal/Rank Loss\n6.143 kWh MAE · 90.8% Coverage!)"]
    ZOO --> FUSE["Quad-Paradigm Meta-Fusion +\nCausal OOF Platt Calibration\n(0.1994 AP · 9/9 Murphy Dominance!)"]
    RM --> FUSE
    TCN --> FUSE
    PAT --> FUSE
    FUSE --> XAI["Exact 256-Coalition Shapley\n(Efficiency Err = 0.00e+00)\n+ Counterfactual Recourse"]
    FUSE --> BESS["Coupled BESS + Load-MPC + TSC\n16/20 (80%) Peaks Prevented\n−54.4% IEEE C57.91 Aging F_AA"]
```

---

## Headline Verified Benchmarks (Strict Zero-Leakage Protocol)

### 1. Locked Holdout (Nov–Dec 2018 · 20 Peaks) & 5-Step Quad-Paradigm Ablation

| Architecture Stage / Policy (Validation-Locked) | Holdout PR-AUC | ROC-AUC | Peaks Caught | Precision | FA/day |
|---|---:|---:|---:|---:|---:|
| Sudden-Rise Baseline | 0.1340 | — | 11/20 | 12.8% | 1.23 |
| **Pure Zero-Python RapidMiner E2E (`00_*.rmp`)** | — | — | **13/20** | **15.7%** | **1.15** |
| **Native RapidMiner v4 Suite (`01–04_*.rmp`)** | 0.1784 | 0.9349 | **15/20** | **19.2%** | **1.03** |
| Stage 1: Physics + Dual-Horizon Bayes (72-Feat) | 0.1807 | 0.9580 | 12/20 (T3) | 20.3% | 0.77 |
| Stage 2: + XGBoost 3.5 + LightGBM 4.7 + ExtraTrees | 0.1829 | 0.9561 | 12/20 (T3) | 18.5% | 0.87 |
| Stage 3: + Native Siemens RapidMiner v4 Suite | 0.1796 | 0.9490 | 13/20 (T3) | 17.8% | 0.98 |
| Stage 4: + CUDA `ChronosSteelNet v2` (rFFT TCN) | 0.1857 | 0.9414 | 16/20 (T3) | 17.8% | 1.21 |
| **Stage 5: Full Quad-Paradigm v4 · Tier 1** | **0.1994** | **0.9439** | **10/20** | **25.0%** | **0.49** |
| **Stage 5: Full Quad-Paradigm v4 · Tier 2** | **0.1994** | **0.9439** | **10/20 (7 early)** | **20.0%** | **0.66** |
| **Stage 5: Full Quad-Paradigm v4 · Tier 3** | **0.1994** | **0.9439** | **15/20 (9 early)** | **17.9%** | **1.13** |

### 2. Pooled 40-Peak Out-of-Sample Proof (May–Dec 2018 · 245 Days)

- **Walk-Forward Tier 3 (May–Oct):** **`16/20` (80% recall, `11` caught 30+ min early!)**
- **Exact Two-Sided McNemar (40 Peaks vs Sudden-Rise):** **`31/40` (77.5%) vs `20/40` (50.0%)**, **`p = 0.0347`**.
- **2,500-Draw Day-Block Bootstrap PR-AUC:** **`0.1208` vs `0.0322` (`3.75×`, 95% CI `[+0.0442, +0.1554]`, `p < 0.0004`)**.
- **Calibrated Murphy Elementary-Score Dominance:** **`9 / 9` (100.0%!)** across every cost ratio $\eta \in [0.01, 0.30]$.
- **December Holiday Curtailment Safety (`max_24h < 45 kWh`):** **`0` false alerts**.
- **Exact Coalitional 8-Domain Shapley (`2^8 = 256` subsets):** **`efficiency_error = 0.00e+00`** (machine-zero exact!).
- **Adversarial Sensor-Fault Stress (15% dropout + ±10% noise):** **0% recall degradation**.

### 3. Coupled Microgrid Digital Twin (Holdout · Strictly Causal)

| Control Architecture | Peaks Prevented | High Slots Cut | kW / kVA Shaved | PF<90% Cut | IEEE C57.91 Aging $F_{AA}$ | CO₂ Shifted | Load Net Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uncontrolled Baseline | 0/20 (0%) | 0 | 0 / 0 | 0.0% | 0.0% (139.4°C) | 0 kg | `0.000000 kWh` |
| 120 kVAr TSC Only | 0/20 (0%) | 0 | 0 / 0 | **65.7%** | −15.8% | 0 kg | `0.000000 kWh` |
| v3 Load-MPC + TSC (80 kW flex) | 15/20 (75%) | 46 | −32.0 / −43.0 | 61.3% | −49.0% | 789.7 kg | `0.000000 kWh` |
| **v4 Load-MPC + 50kW/100kWh BESS + TSC** | **16/20 (80%)** | **59** | **−32.0 / −43.0** | **58.1%** | **−54.4% (129.4°C)** | **1,418.2 kg** | **`0.000000 kWh`** |

---

## Native Siemens RapidMiner AI Studio 2609.0.2 Workflows (All 9 Executed)

- `rapidminer/native_suite/00_pure_rapidminer_end_to_end.rmp` — **100% Zero-Python** raw-CSV → 14 lags → H2O GBT & Parallel RF (**13/20**)
- `rapidminer/native_suite/01_native_prep_and_audit.rmp` — AC phasor & CO₂ telemetry audit (35,040 rows)
- `rapidminer/native_suite/02_native_multi_family_automodel.rmp` — 5 native model families on 72 features
- `rapidminer/native_suite/03_native_ensemble_scoring.rmp` — 4-family `concurrency:join` + ISA-18.2 tiering
- `rapidminer/native_suite/04_v4_master_automl_pipeline.rmp` — **NEW v4:** Native Information-Gain & Gini feature weights + tuned RF/GBT + AUC evaluation
- `rapidminer/walk_forward_64/walk_forward_64.rmp` — 24 monthly walk-forward branches (May–Oct)
- `rapidminer/advanced_peak_warning.rmp`, `rapidminer/peak_warning.rmp`, `rapidminer/lead_time/lead_time.rmp`

---

## Full End-to-End Reproduction

```bash
python -m pip install -r requirements.txt
python peak_warning.py --export && python train_peak_warning.py --holdout
python build_pure_rapidminer_e2e.py      # 100% zero-Python 00_*.rmp
python run_native_rapidminer_64.py       # Stages 01-03 + 24-branch WF
python build_v4_master_rapidminer.py     # Stage 04 IG/Gini weights + tuned RF/GBT
python temporal_tcn.py                   # GPU ChronosSteelNet v2 (rFFT TCN-Attn)
python patch_furnace_transformer.py      # GPU PatchFurnaceTransformer v4 (RoPE+FiLM)
python advanced_pipeline.py              # v3 fusion & OOF Platt baseline
python quad_paradigm_v4.py               # Full Quad-Paradigm v4 + 40-peak + 9/9 Murphy
python counterfactual_xai.py             # Exact 256-coalition Shapley & recourse
python bess_grid_twin.py                 # Coupled BESS + Load-MPC + TSC + IEEE C57.91
python generate_v4_figures.py            # 8 publication-grade 300-DPI figures
python build_iedc_pptx.py                # 16-slide editable PPTX
python build_command_center.py           # Unified offline Command Center v4
python build_iedc_demo_video.py          # 5-15 min Full-HD narrated YouTube video
pytest -v                                # 20/20 automated checks
python build_submission_package.py       # Builds IEDC_Balaharish_Saravanan.zip
```

## Data Attribution & Scope Honesty

Sathishkumar V E, Changsun Shin, and Yongyun Cho (2023), [Steel Industry Energy Consumption](https://doi.org/10.24432/C52G8C), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All tariff dollar ranges in `bess_grid_twin.json` are explicitly marked as illustrative parametric sensitivities on a 629 kW pilot meter — never claimed confidential site contract bills.
