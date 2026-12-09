# CHRONOS-STEEL v3: Industrial Peak-Load, Power-Factor & Carbon Digital Twin

[![Siemens Data Quest 2026](https://img.shields.io/badge/Siemens%20Data%20Quest-2026%20Energy%20Theme-009999?style=for-the-badge)](https://github.com/balax-24/chronos-steel-siemens-dataquest-2026)
[![RapidMiner AI Studio](https://img.shields.io/badge/RapidMiner%20AI%20Studio-2609.0.2%20(8%20Executed%20RMPs)-FF6B00?style=for-the-badge)](rapidminer/native_suite/)
[![Pytest Verified](https://img.shields.io/badge/Pytest-15%2F15%20PASSED-2ea44f?style=for-the-badge)](tests/test_peak_warning.py)
[![Zero Leakage](https://img.shields.io/badge/Future%20Leakage-%CE%94%20%3D%200.0000000000-007f73?style=for-the-badge)](tests/test_peak_warning.py)
[![License: MIT](https://img.shields.io/badge/License-MIT%20%2B%20CC%20BY%204.0-blue?style=for-the-badge)](LICENSE)

> **Interactive Deliverables:** Open [START_HERE.html](START_HERE.html), the offline [CHRONOS-STEEL v3 Command Center](results/command_center.html), or the print-ready 2-page [Executive Technical Brief](results/EXECUTIVE_REPORT.html).  
> **Live GitHub Pages (once Pages is enabled on `main`):** [Interactive Command Center](https://balax-24.github.io/chronos-steel-siemens-dataquest-2026/results/command_center.html) · [Executive Brief (PDF-Ready)](https://balax-24.github.io/chronos-steel-siemens-dataquest-2026/results/EXECUTIVE_REPORT.html)

**CHRONOS-STEEL v3** solves the three-way coupled electrical crisis of an Electric Arc Furnace (EAF) & Rolling Mill facility (`data/Steel_industry_data.csv`, 35,040 continuous 15-minute intervals from Gwangyang, South Korea):

1. **Pre-Threshold Sustained Active Demand-Ratchet Peaks ($\ge 45\text{ min}$ at $\ge 102.02\text{ kWh}$ / $408.1\text{ kW}$):** Warns shift operators **15–60 minutes ahead** while the meter is still sub-threshold, separating sustained sequence-casting heats from transient 1–2 slot EAF arc spikes.
2. **Inductive Power-Factor Collapse & Substation Transformer Overload ($\text{kVA}$, $\text{PF}_{\text{lag}} < 90\%$):** 4,080 / 9,079 (44.9%) active-furnace intervals drop below 90% power factor, inflating peak substation apparent load to `701.38 kVA` (`+72.7 kVA` above the `628.72 kW` active peak).
3. **Variable Scope-2 Carbon Surges (`CO2(tCO2)`) & Rebound-Safe Ratchet Prevention:** Specific carbon intensity varies $2.24\times$ (`0.308–0.690 kg CO2/kWh`), solved via closed-loop **Sliding-Window 3-Slot Ratchet-Notch Tube-MPC** with causal valley-only energy payback (`0.000000 kWh` net error).

---

## System Architecture

```mermaid
flowchart LR
    RAW["Raw 15-Min Steel Telemetry\n(35,040 Intervals · Gwangyang)"] --> PURE["00_pure_rapidminer_end_to_end.rmp\n100% Zero-Python Native RM E2E\n13/20 Holdout (15.7% · 1.15 FA/d)"]
    RAW --> PHYS["72-Feature Causal Physics Engine\n(EAF Tap-Dip · 4h rFFT · AC Phasor\nOvertime-Wknd · Zero Leakage Δ=0)"]
    PHYS --> RM["Executed Siemens RapidMiner Suite\nStages 01–03 + 24-Branch WF\n(RF · GLM · GBT · 5-Class · DL)"]
    RAW --> TCN["GPU ChronosSteelNet v2\n(16ch Multi-Day + 4h rFFT\nDilated TCN + 4-Head Attention\nNon-Crossing [q10..q95] Fan)"]
    PHYS --> BAYES["Dual-Horizon Bayes-Contrastive\nPersistence & Surge Models"]
    RM --> FUSE["Tri-Paradigm Fusion +\nCausal OOF Platt Calibration\n(8/9 Murphy Dominance · 3.77× AP)"]
    TCN --> FUSE
    BAYES --> FUSE
    FUSE --> ACI["4-Regime Mondrian ACI\n& 4-Channel PSI Drift"]
    FUSE --> MPC["Ratchet-Notch Tube-MPC +\nValley-Only Interlock +\n120 kVAr TSC Capacitor Twin\n15–16/20 Peaks Prevented · 0.000 kWh Err"]
    MPC --> UI["Offline Command Center +\nLive What-If Twin + Executive Brief"]
```

---

## Headline Verified Benchmarks (Strict Zero-Leakage Protocol)

- **Zero-Leakage Enforcement:** `Load_Type` and target-interval derived columns are strictly excluded; all 72 features at $t$ access only indices $\le t$; empirical shift-hazard priors fit strictly on `< train_stop - 6`; verified to **`0.0000000000`** delta by `test_adversarial_zero_future_leakage_72_features`.

### 1. Locked Holdout (Nov–Dec 2018 · 20 Eligible Peaks · Cutoffs & Platt Calibrator Frozen on Sep–Oct Validation)

| Policy / Architecture | Peaks Caught | 30+ min Early | Alert Precision | False Alerts/day | Holdout PR-AUC |
|---|---:|---:|---:|---:|---:|
| Latest Load baseline | 9/20 | 4 | 15.3% | 0.82 | — |
| Sudden Rise baseline | 11/20 | 8 | 12.8% | 1.23 | 0.1340 |
| **Pure Zero-Python RapidMiner E2E Consensus** | **13/20** | **7** | **15.7%** | **1.15** | — |
| Native RapidMiner 14-Feat Logistic | 9/20 | 4 | 15.8% | 0.79 | — |
| Native RapidMiner 14-Feat Boosted | 14/20 | 8 | 18.4% | 1.02 | 0.1579 |
| Native RapidMiner 72-Feat Random Forest | 12/20 | 6 | 20.7% | 0.75 | — |
| Native RapidMiner 72-Feat H2O GLM | 11/20 | 6 | 18.6% | 0.79 | — |
| **CHRONOS-STEEL v3 Tier 1 · Actionable Alarm** | **11/20** | **5** | **22.5%** | **0.62** | **0.1974** |
| **CHRONOS-STEEL v3 Tier 2 · Balanced Alert** | **12/20** | **6** | **17.7%** | **0.92** | **0.1974** |
| **CHRONOS-STEEL v3 Tier 3 · High-Recall Early Watch** | **15/20** | **8** | **17.7%** | **1.15** | **0.1974** |

### 2. Pooled 40-Peak Out-of-Sample Proof (May–Dec 2018 · 245 OOS Days)

- **Exact Two-Sided McNemar vs Sudden-Rise:** **`31/40` (77.5%)** vs **`20/40` (50.0%)** (`16` vs `5` discordant peaks, **`p = 0.0266`**).
- **2,500-Draw Day-Block Bootstrap PR-AUC:** **`0.1214`** vs **`0.0322`** (**`3.77×`**, `ΔAP = +0.0892`, 95% CI `[+0.0466, +0.1569]`, **`p < 0.0004`**).
- **Calibrated Murphy Elementary-Score Dominance (Ehm et al., JRSS-B 2016):** **8/9 $\eta$ thresholds dominated** (**100% dominated across all operational industrial ratchet regimes $\eta \in [0.01, 0.16]$** plus $\eta = 0.30$).
- **December Holiday Curtailment Safety (`max_24h < 45 kWh`):** **`0` false alerts** across Tiers 1, 2, and 3.
- **Adversarial Sensor-Fault Stress (15% packet dropout + ±10% multi-sensor noise):** **0% recall degradation** (`11/20` at Tier 1, `15/20` at Tier 3).

### 3. Closed-Loop Ratchet-Notch Tube-MPC + Valley-Only Interlock + 120 kVAr Capacitor Twin

| Flexibility Cap (% Plant Peak) | Sustained Peaks Prevented | High Slots Cut | Peak Active Shaved | Peak Apparent Shaved | Net Energy Error |
|---:|---:|---:|---:|---:|---:|
| `40 kW` (`6.4%`) | **13/20 (65%)** | 33 | −32.0 kW | −35.62 kVA | `0.000000 kWh` |
| `60 kW` (`9.5%`) | **16/20 (80%)** | 39 | −32.0 kW | −42.98 kVA | `0.000000 kWh` |
| **`80 kW` (`12.7%`, Nominal)** | **15/20 (75%)** | **43** | **−32.0 kW** | **−42.98 kVA** | **`0.000000 kWh`** |
| `96 kW` (`15.3%`) | **15/20 (75%)** | 44 | −32.0 kW | −42.98 kVA | `0.000000 kWh` |
| `112 kW` (`17.8%`) | **16/20 (80%)** | 44 | −32.0 kW | −42.98 kVA | `0.000000 kWh` |

At nominal `80 kW` flexibility, Ratchet-Notch MPC eliminates **62.2%–62.3% (`409–410 / 658`)** of active `PF < 90%` violations, cuts **57** substation kVA overload slots, and shifts **746.9–756.8 kg CO₂** from peaks into lower-carbon valleys with **`0.000000 kWh`** net energy loss.

---

## Native Siemens RapidMiner AI Studio 2609.0.2 Workflows (All 8 Executed)

| Workflow File | Role & Native Operators |
|---|---|
| [`00_pure_rapidminer_end_to_end.rmp`](rapidminer/native_suite/00_pure_rapidminer_end_to_end.rmp) | **100% Zero-Python Proof:** Raw CSV → `nominal_to_date` → `sort` → 14 `time_series:lag_series_with_default_lag` → `blending:generate_columns` → `select_attributes` (excludes leads & `Load_Type`) → chronological `filter_examples` → `h2o:gradient_boosted_trees` & `concurrency:parallel_random_forest` (**13/20 holdout**). |
| [`01_native_prep_and_audit.rmp`](rapidminer/native_suite/01_native_prep_and_audit.rmp) | Raw CSV ingestion + native `blending:generate_columns` AC phasor (`kVA`, `Q/P`, `PF deficit`, `kg CO2/kWh`) audit on 35,040 rows. |
| [`02_native_multi_family_automodel.rmp`](rapidminer/native_suite/02_native_multi_family_automodel.rmp) | Trains & scores 5 native model families on 72-feature splits (`H2O GLM`, `H2O GBT`, `H2O Deep Learning`, `Parallel RF`, `H2O 5-Class Lead`). |
| [`03_native_ensemble_scoring.rmp`](rapidminer/native_suite/03_native_ensemble_scoring.rmp) | Native 4-family inner `concurrency:join` on `row_id` + native ISA-18.2 Tier 1–3 flagging. |
| [`walk_forward_64.rmp`](rapidminer/walk_forward_64/walk_forward_64.rmp) | 24 native 72-feature H2O GBT Binary & 5-Class Lead branches across all 6 May–October walk-forward folds. |
| [`peak_warning.rmp`](rapidminer/peak_warning.rmp) & [`lead_time.rmp`](rapidminer/lead_time/lead_time.rmp) | Original 14-feature locked holdout & walk-forward reference benchmarks. |

---

## Full End-to-End Reproduction

```bash
python -m pip install -r requirements.txt
python peak_warning.py --export
python train_peak_warning.py --holdout
python build_replay.py
python build_rapidminer.py
python false_alert_audit.py
python build_pure_rapidminer_e2e.py    # Executes 100% zero-Python 00_pure_rapidminer_end_to_end.rmp in AI Studio 2609.0.2
python run_native_rapidminer_64.py     # Exports 72-feature CSVs & executes Stages 1-3 + WF in AI Studio 2609.0.2
python temporal_tcn.py                 # Trains GPU ChronosSteelNet v2 (16ch Multi-Day + rFFT Spectral + Dilated TCN + 4-Head Attn)
python advanced_pipeline.py            # Runs 72-feature Dual-Horizon Tri-Paradigm Fusion + Causal OOF Platt Calibration
python conformal_aci.py                # Runs 4-Regime Gibbs-Candes Mondrian ACI & 4-Channel PSI Drift
python dispatch_optimizer.py           # Runs Ratchet-Notch Tube-MPC + Valley-Only Interlock + 120 kVAr TSC Capacitor Twin
python verification_suite.py           # Runs Pooled 40-Peak McNemar, 245-Day Bootstrap AP, Calibrated Murphy & Stress Matrix
python build_executive_report.py       # Renders print-ready 2-page results/EXECUTIVE_REPORT.html
python build_command_center.py         # Renders unified offline results/command_center.html
pytest -v                              # Runs all 15 automated zero-leakage, XML, pure-RM, MILP, Murphy & Pareto checks
```

Live single-meter scoring on any continuous CSV with $\ge 97$ quarter-hour readings:
```bash
python score_latest.py path/to/meter.csv --advanced
```

---

## Data Attribution & Scope Honesty

Sathishkumar V E, Changsun Shin, and Yongyun Cho (2023), [Steel Industry Energy Consumption](https://doi.org/10.24432/C52G8C), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All measurements come from one South Korean steel facility in 2018; therefore we report exact physical reductions (kW, kVA, PF violations, kg CO₂) across a transparent flexibility Pareto curve (40–112 kW) rather than claiming unverified confidential contract dollar savings.
