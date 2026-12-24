# Lead-time model and alarm budget

The original RapidMiner models and November–December results remain the locked holdout benchmark. The follow-on experiment asks whether predicting how far away a peak is improves warning performance. It uses only January–October 2018 data and has Python and native RapidMiner implementations.

## How the experiment works

- Train a five-class boosted-tree model for the earliest qualifying onset: no peak within an hour, or onset in 15, 30, 45, or 60 minutes. The warning score adds the 30-, 45-, and 60-minute class probabilities and gives the 15-minute class 35% weight. This score prioritizes lead time and is not a calibrated probability of a peak.
- Evaluate six monthly folds from May through October. In each fold, train on data before the calibration month, calibrate the alert threshold in that month, and score the following month. The peak threshold is computed independently from each fold's training data. Every policy in a fold uses the same eligible events.
- Compare against the original sudden-rise rule, a sudden-rise rule using the same alert calibration as the models, and a binary boosted-tree classifier. The shared calibration targets at most 1.4 alerts per day on average. A calibration month with no eligible events uses the alert volume to set its cutoff.
- Apply an optional hard limit of two alerts in any rolling 24 hours, with a one-hour cooldown. The reserved-slot variant spends the second slot only when its score exceeds the 75th percentile of qualifying alert scores in the calibration month. Cap state starts empty at each scoring month boundary.

Reproduce the Python experiment with `python walk_forward.py`. The per-month data, thresholds, warning counts, and scores are in `results/walk_forward.json`.

## Native RapidMiner workflow

1. Run `python native_lead_time.py prepare` to generate the monthly CSV inputs and `rapidminer/lead_time/lead_time.rmp`. Repeat preparation when moving the project to a new path.
2. Run the process in AI Studio 2609.0.2, or pass its path to the batch launcher with `-f`. It trains multinomial H2O boosted trees and exports five class probabilities for each calibration and scoring row.
3. Run `python native_lead_time.py evaluate` to validate row alignment and probability sums, then apply the same lead-time policy and report monthly results in `results/native_lead_time.json`. The comparative binary learner remains the Python reference.

The native process completed all twelve calibration and test exports in AI Studio 2609.0.2. Run `python build_lead_demo.py` to regenerate the [interactive example](results/native_lead_demo.html) from an observed warning.

| Native development policies | Peaks caught | At least 30 min early | False alerts |
|---|---:|---:|---:|
| Original sudden-rise rule | 9/20 | 5 | 197 |
| Native lead-time model | 11/20 | 7 | 156 |
| Native lead-time model, rolling cap | 7/20 | 6 | 80 |
| Native lead-time model, reserved second slot | 3/20 | 3 | 64 |

The uncapped native model caught two additional peaks at least 30 minutes early and issued 41 fewer false alerts than the original sudden-rise rule. A more restrictive policy can reduce incident review load further at the cost of missed peaks.

## Python reference development results

| Policy | Peaks caught | At least 30 min early | False alerts per day |
|---|---:|---:|---:|
| Original sudden-rise rule | 9/20 | 5 | 1.07 |
| Sudden rise, matched calibration | 8/20 | 5 | 0.79 |
| Binary boosted trees | 10/20 | 7 | 1.00 |
| Lead-time model | 13/20 | 9 | 1.09 |
| Lead-time model, rolling cap | 7/20 | 6 | 0.59 |
| Lead-time model, reserved second slot | 7/20 | 5 | 0.42 |

The lead-time model caught four more peaks at least 30 minutes early than the original sudden-rise rule, with similar false alerts per day. Compared with the hard cap alone, reserving the second slot removed 31 false alarms, kept the same total event catches and lost one warning at least 30 minutes early. These are distinct operating points for operators who value early warning or have strict alarm limits.

These folds share a site and overlapping training data. October accounts for 12 of the 20 eligible peaks. The lead-time experiment was designed after the original prototype was evaluated and remains development evidence. Freeze the policy and evaluate on new plant data before claiming a general performance improvement.
