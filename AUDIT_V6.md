# What changed from v5 to v6, and why

Before the contest submission we checked every v5 headline against the code and the data. Several did not hold. This file lists what was wrong, how we know, and what v6 does instead. The v3–v5 material is kept in the repository's `archive/` folder and is not part of the submission.

| v5 claim | What the check found | v6 |
|---|---|---|
| "Holdout touched once" | Two rule features (shoulder dip, saturation arming) were written after looking at missed Nov–Dec peaks | Both features removed. Nov–Dec is called a development holdout everywhere |
| Six-month walk-forward is out of sample | Fusion weights were fitted on Sep–Oct labels, then applied to May–Oct | No fixed fusion weights. The online mixture only uses labels that were already observable |
| 32 of 40 peaks against 20 of 40 for the baseline | The model was allowed 409 alerts and the baseline 292 | Every method gets the same alert budget, set before the scored month |
| p = 0.0000 | This is the floor of a 2,500-draw bootstrap | Exact McNemar tests and day-clustered confidence intervals |
| Risk control: 7 of 7 targets met | Calibrated and tested on the same Nov–Dec peaks, with a tolerance of 0.01 | Calibrated on May–Oct, applied unchanged to Nov–Dec, reported as it falls |
| 1,810 kg of CO₂ shifted; carbon intensity varies 2.24 times | The CO₂ column equals 0.458 kg/kWh rounded to 10 kg in 99.7% of rows, so the variation is rounding | Carbon follows purchased energy only. The controller uses slightly more energy, so it emits slightly more |
| 98.25% fewer power-factor violations | Leading reactive power from over-compensation was not counted. Counted, the v5 controller left 107 of 790 | The inverter now corrects lagging and leading power. 13 of 790 remain, counted both ways |
| Forecast-driven controller prevents 16 of 20 peaks | The v5 controller reached the same result with no alarm at all (`results/grid_v6.json`) | New demand-cap controller (`peak_shaving_v6.py`). Warnings add 24 kW of monthly peak reduction, checked against the same warnings on random days |
| Edge scoring under 10 ms | Measured median 18.45 ms and 95th percentile 44.8 ms | Claim removed. Either figure is far below the 15-minute metering interval |
| Granger tests prove cause | Granger tests show predictive order, not cause | Claim removed |

## A mistake we caught in v6 itself

The first run of RapidMiner process 06 used a Vote ensemble and gave a blocked AUC of 0.583. Vote counts hard votes, so with rare peaks nearly every reading got the same score. The three learners are now validated separately with their own confidences and score 0.931 to 0.942.

## What still limits these results

- One plant, one year, 40 scored peaks. Confidence intervals are wide.
- Nov–Dec was inspected during earlier versions, and we chose to recommend the RapidMiner suite after seeing all results. Only a live pilot can confirm either.
- The prior tables in the feature set are fitted on January–August, so the blocked cross-validation inside that period is slightly optimistic. The Sep–Oct and Nov–Dec scores are not affected.
- Battery, inverter, transformer and deferrable-load sizes are assumptions, not site data. Savings in money are not claimed.
