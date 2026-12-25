# CHRONOS-STEEL v6: warning a steel plant before its demand peaks

An early-warning system for sustained electricity demand peaks, built with Siemens RapidMiner AI Studio and Python on one year of 15-minute data from a steel plant in Gwangyang, South Korea. Entry for the Data Science Contest, IEDC Summit 2026, by Balaharish Saravanan, Sri Sai Ram Institute of Technology.

**Start here:** [demo video (11 min)](https://youtu.be/2obOvbgdXK4) · [slides](CHRONOS_STEEL_v6_IEDC_Summit_2026.pptx) · [interactive replay](results/command_center.html) (download it, then open it in any browser; works offline) · [what we corrected and why](AUDIT_V6.md)

![Demand on 22 November 2018. The warning comes at 08:00 with the plant almost idle, and the sustained peak starts at 08:45](results/figures_v6/example_day.png)

## Results

Eight months the models had not been trained on (May–Dec 2018, 245 days, 40 sustained peaks). Every method gets the same budget of 1.46 alerts a day, fixed before each period starts.

| Method | Peaks warned in advance | Alerts | At least 30 min ahead |
|---|---:|---:|---:|
| **RapidMiner suite (recommended)** | **33 of 40** | **373** | **23** |
| Physics features + trees | 33 | 377 | 20 |
| TCN (deep learning) | 33 | 409 | 20 |
| Online Bayesian mixture of six models | 33 | 412 | 22 |
| Average of all six models | 32 | 398 | 20 |
| HMM features + boosting | 30 | 420 | 17 |
| Patch transformer (deep learning) | 29 | 386 | 19 |
| State-space network (deep learning) | 28 | 418 | 17 |
| Sudden-rise rule (baseline) | 21 | 354 | 15 |

- **Against the baseline:** 14 peaks only the RapidMiner suite caught, 2 only the rule caught (exact McNemar p = 0.004).
- **Value to a controller:** in simulation, a 50 kW battery and 80 kW of flexible load cut the average monthly peak by 52 kW without warnings and by 76 kW with them (551 kW to 475 kW). The same warnings moved to random days gave 58 kW on average, and none of 400 shifts reached 76 kW.
- **False alerts:** about 1 alert in 11 is followed by a sustained peak. This suits responses that are cheap and reversible.
- **More complex models did not help.** All six land between 28 and 33 peaks, which suggests the meter data is the limit. The next gain needs new data, such as the furnace schedule.
- **Probabilities:** the model confidence set on log loss favours physics + trees over RapidMiner. Use the RapidMiner score to rank risk, not as an exact probability.

November and December were looked at while earlier versions were built, and we chose the recommended model after seeing the results. Only a live pilot can confirm it. Equipment sizes are assumptions, not site data. See [AUDIT_V6.md](AUDIT_V6.md).

## RapidMiner processes

All 11 were executed in AI Studio 2609.0.2. The demo video shows processes 00 and 06 running in Studio. Both open as a laid-out diagram and show their scores, model or ROC curves in the Results view. File paths inside them are absolute, so set the paths in the Read CSV and Write CSV operators to your folder first.

| Process | What it does |
|---|---|
| `rapidminer/native_suite/00_pure_rapidminer_end_to_end.rmp` | Raw CSV to scored warnings, no Python |
| `rapidminer/native_suite/01_native_prep_and_audit.rmp` | Power-quality columns and checks |
| `rapidminer/native_suite/02_native_multi_family_automodel.rmp` | Five model families on 72 features |
| `rapidminer/native_suite/03_native_ensemble_scoring.rmp` | Joins four families, assigns alarm tiers |
| `rapidminer/native_suite/04_v4_master_automl_pipeline.rmp` | Feature weights, tuned forest and GBT, AUC |
| `rapidminer/native_suite/05_v5_unsupervised_regime_anomaly.rmp` | k-means regimes and outliers |
| `rapidminer/native_suite/06_v6_blocked_validation.rmp` | Three learners, blocked against shuffled cross-validation |
| `rapidminer/walk_forward_64/walk_forward_64.rmp` | 24 models: four lead times in each of six months |
| `rapidminer/lead_time/lead_time.rmp`, `rapidminer/advanced_peak_warning.rmp`, `rapidminer/peak_warning.rmp` | Earlier lead-time and baseline processes |

The "RapidMiner suite" in the results is the walk-forward process for May–Oct, and processes 02, 03 and 04 combined for Nov–Dec.

## Reproduce

Python 3.12. RapidMiner's scored outputs and the deep models' predictions are included, so neither RapidMiner nor a GPU is needed.

```bash
git clone https://github.com/balax-24/chronos-steel-siemens-dataquest-2026.git
cd chronos-steel-siemens-dataquest-2026
pip install -r requirements.txt
pytest -q                       # 30 checks: leakage, causality, statistics, energy balance
```

To recompute every result, run these in order:

```bash
python v6_fold_scores.py        # out-of-sample scores for six models (about 15 min on 12 cores)
python prequential_v6.py        # equal-budget comparison, mixture, statistics
python crc_v6.py                # risk control: calibrated May–Oct, tested Nov–Dec
python peak_shaving_v6.py       # what warnings are worth to a controller
python grid_v6.py               # power quality and stress cases
python generate_v6_figures.py && python build_dashboard_v6.py && python build_deck_v6.py
```

`python build_v6_rapidminer.py` rebuilds and runs process 06, and needs RapidMiner AI Studio.

## What is where

| Path | Contents |
|---|---|
| `rapidminer/` | The 11 processes and the scores they wrote |
| `*_v6.py` | The current analysis, in the order above |
| `physics_engine.py`, `hmm_metallurgy.py`, `advanced_pipeline.py` | Features and tree models |
| `temporal_tcn.py`, `patch_furnace_transformer.py`, `s4_state_space_net.py` | Deep-model training |
| `build_*rapidminer*.py`, `build_native_suite.py` | Scripts that write and run the RapidMiner processes |
| `results/` | Result files, figures, interactive replay, video narration and footage |
| `tests/` | Automated checks |
| `archive/` (GitHub only, not in the ZIP) | Versions 3 to 5, kept for history. Several of their claims did not hold; see the audit |

## Data and licence

Sathishkumar V E, Changsun Shin and Yongyun Cho, [Steel Industry Energy Consumption](https://doi.org/10.24432/C52G8C), UCI Machine Learning Repository, CC BY 4.0. Code: [MIT](LICENSE).
