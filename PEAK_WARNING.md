# Early warning for sustained steel-plant electricity peaks

This is the chosen Energy entry. It supersedes the single-interval forecast in [the competition plan](COMPETITION_PLAN.md). The model's job is to warn the shift operator that a sustained peak is about to begin, while the meter is still below the peak threshold. The operator can then review whether a discretionary load can wait.

## Define the prediction and the decision

- Issue a prediction every 15 minutes while current consumption is below the peak threshold.
- A peak starts with a threshold crossing followed by at least two additional readings at or above the threshold. This requires 45 minutes of high consumption. The training-only 95th-percentile threshold is 102.02 kWh per 15-minute interval.
- Label a row positive when an eligible peak starts 15, 30, 45, or 60 minutes after it. Future values determine labels only. Each true event can earn credit for one warning, and a one-hour cooldown suppresses repeated alerts.
- Calibrate the baseline thresholds on January–August with an average budget of two alerts per day. Measure actual warning counts, event recall, alert precision, and lead time on September–October. Reserve November–December for the final comparison.

## First validation benchmark

The feature export has 22,058 training and 5,640 validation rows. There are 14 eligible validation peaks across 61 days. Scores below come from the local Python benchmark.

| Warning rule | Peaks caught | Precision | False alerts per day | Peaks caught 30+ minutes early |
|---|---:|---:|---:|---:|
| Latest load exceeds a learned warning cutoff | 7/14 | 8.0% | 1.31 | 5 |
| Latest 15-minute increase exceeds a learned cutoff | 8/14 | 9.0% | 1.33 | 5 |

Aim to catch at least eight validation peaks with fewer false alerts than the increment rule and at least five warnings with 30 minutes of lead time. Report all three results even if the model misses the target. Fourteen events provide limited statistical evidence, so include counts and examples.

## Build in AI Studio

1. Run `python peak_warning.py --export` from this workspace to regenerate `data/peak_warning_features.csv`. The CSV is a development reference. Confirm the submission rules for external preparation and reproduce the required transformations in AI Studio when applicable.
2. Import the CSV and set `peak_within_hour` as the binominal label. Split by the supplied `split` column. Exclude `onset_time`, `issue_time`, and `split` from the predictors. Carry the timestamps alongside predictions for the replay and event scoring.
3. Train logistic regression and gradient boosted trees. Use the positive-class confidence to generate an alert score. Compare model alerts with both baselines under the same cooldown. Use chronological training blocks to tune thresholds, and use validation to choose the workflow before opening the test period.
4. For the demo, freeze at an issue time with the last observed meter reading and the alert decision, then advance the replay to show the actual peak. Include a false alert and a missed onset to demonstrate the trade-off.
