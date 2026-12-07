# Data Quest 2026 competition plan

## Entry concept

**Energy theme — 15-minute industrial peak-load warning.** Give a steel plant shift operator a short warning to review a discretionary load before the next high-consumption interval. Replay historical meter readings through Siemens ICX AI Studio and show the observed reading, next-interval forecast, alert threshold, and the subsequent actual reading. Use a configurable threshold and describe the initial percentile as a proxy for a peak. A real plant would set its operating threshold against its contract, equipment and operating constraints.

## Lessons from the 2025 demonstrations

The supplied valid-submissions list links these three entries. A [public Altair/Siemens announcement](https://in.linkedin.com/in/purnachandrasekhar) identifies Nikil as first, Nirlesh as second, and Madhumitha as third at the 2025 Sairam contest. [Nikil's own post](https://in.linkedin.com/in/nikillogesh) confirms first place. The notes below come from the videos' descriptions and transcripts. The current SGGSIE&T contest's scoring rubric is still unconfirmed.

| Entry | What the entrant demonstrated | Apply to this entry |
|---|---|---|
| [Nikil Logesh J](https://www.youtube.com/watch?v=CY9K5aRqKXQ) | Hospital length-of-stay and readmission predictions tied to resource planning, with three model families, explainability, and an application demo. | Name the operator and the decision in the opening sentence. Show both the forecast and the alert decision on a real replay case. Explain which available signals the model uses. |
| [Nirlesh Saravanan C O](https://www.youtube.com/watch?v=G-pFdPKIv_A) | A facial-expression input and a music classification workflow joined into one usable output, a Spotify track recommendation. | Demonstrate one complete path from a meter reading to a decision. Bundle the process and its required assets so the demonstration can be reproduced. |
| [Madhumitha G](https://www.youtube.com/watch?v=q8BxA4XPc28) | NVIDIA daily-high regression, showing Turbo Prep, six Auto Model candidates, and an accuracy versus runtime trade-off. | Show preparation and model selection inside AI Studio. Compare fewer models on the same future-date blocks, then justify the selected model using forecast error, alert quality, and simplicity. |

## Build and evaluation

1. **Reproduce the data import.** Bring in the [UCI Steel Industry Energy Consumption dataset](https://doi.org/10.24432/C52G8C) as 15-minute data. Verify types, interval continuity, date ordering and uniqueness. Add the source, CC BY 4.0 attribution, and the exact import procedure to the project package.
2. **Build rows for a real forecast.** For target time T, use observed consumption through T minus 15 minutes. Start with consumption at T minus 15, 30 and 60 minutes, a rolling mean ending at T minus 15, the same slot yesterday and last week, quarter-hour of day, and weekday. Require exact timestamp matches for lagged values. Exclude contemporaneous target-side measurements and load categories with uncertain availability.
3. **Fix the time splits before comparing models.** Train on January through August 2018, validate on September and October, and reserve November and December for final testing. Use the same scoreable timestamps for all candidates and baselines. Fit any imputation or scaling on training data. Use observation history from before each prediction, including history from the preceding period at a split boundary.
4. **Establish the controls.** Score the latest reading and same-slot-yesterday baselines. Train a linear regressor and gradient boosted trees in AI Studio as the first two model candidates. Compare validation MAE and RMSE in kWh, error on peak intervals, and errors during fast upward ramps. Lock the selected model and alert rule before reporting holdout results.
5. **Measure alert quality where it matters.** Define a true peak from a training-only 95th-percentile consumption threshold. Tune the forecast alert trigger on validation data. Report test precision, recall, false alarms per day, and event-level early warnings as well as per-interval performance. Group contiguous true exceedances as one event and count an early warning only if it comes before that event begins. Include the persistence baseline at comparable false-alert frequency. If the model offers little improvement, present the simpler workflow and show where the available inputs limit warning.
6. **Make the decision visible.** In the demo, freeze at a forecast issue timestamp, show the signals available at that moment, run the scoring process, then reveal the next actual reading. Use one successful early warning and one honest miss or false alarm. Label the demo a historical replay. Support decision claims with measured evidence and leave savings estimates for a future study with tariffs and operating data.

### AI Studio process layout

- **Prepare.** Read CSV, parse the timestamp, sort ascending, select consumption and forecast-safe calendar fields, then create the lag inputs. After verifying the 15-minute grid, row lags 1, 2, 4, 96, and 672 correspond to the planned offsets. Verify a few rows against the source before using the lagged output. [AI Studio Lag operator](https://docs.rapidminer.com/latest/studio/operators/modeling/time_series/transformation/lag_series_with_default_lag.html)
- **Train and compare.** Mark the current row's consumption as the label and use date-based filters for the three partitions. Run the two baseline predictions as generated attributes and compare them to linear regression and Gradient Boosted Trees. Carry the target timestamp through to the prediction table as an identifier. [AI Studio Gradient Boosted Trees operator](https://docs.rapidminer.com/latest/studio/operators/modeling/predictive/trees/gradient_boosted_trees.html)
- **Replay.** Export a timestamped scoring table with issue time, target time, last meter reading, predicted consumption, alert flag, and actual consumption. Keep the actual available only for retrospective evaluation. A chart and one event timeline are enough to show how the workflow behaves.

### Initial data and baseline check

The initial local CSV audit found 35,040 unique timestamps, a continuous 15-minute cadence and zero blank cells. A Python spot check over all 5,856 September–October target slots gave **5.875 kWh MAE** and **13.091 kWh RMSE** for persistence, versus **15.425 kWh MAE** and **28.849 kWh RMSE** for the same slot yesterday. Reproduce these in AI Studio and compare all candidates on the same scoreable timestamps. The November–December test block remains reserved.

## Dated milestones (IST)

| Dates | Deliverable and acceptance check |
|---|---|
| Dec 7–10 | Install and activate AI Studio, import the source CSV, and verify the data audit and baseline against a small hand-checked set of forecast rows. |
| Dec 11–15 | Build the two model candidates and both baselines in AI Studio. Confirm the label and all lags against timestamps before comparing validation results. |
| Dec 16–20 | Lock the tentative alert design and draft the demo outline. Finish mandatory event registration by Dec 20 at 11:59 PM. |
| Dec 21 | Use the 10:00 AM clarification session to verify the required AI Studio edition, allowed external data and assistance, official scoring criteria, and the accepted files or video duration. Adjust the plan if the organizer specifies a different requirement. |
| Dec 22–25 | Freeze the workflow and thresholds, score the held-out months, and document errors, baselines and reproducibility. |
| Dec 26–29 | Record the demonstration, prepare the organizer-required artifacts, and rerun from a fresh AI Studio workspace with only the packaged files and documented dependencies. |
| Dec 30–31 | Check permissions, open every final artifact, preserve a local copy, and aim to submit Dec 30. Official deadline is Dec 31 at 11:59 PM. |

## Submission evidence and rehearsal

- Prepare an AI Studio process export, a source and run guide, a one-page results table, and a short screen recording as working artifacts. Map these to what the official form requests when it arrives.
- Open the demo with the operator's decision and the 15-minute lead time. Show how a forecast row is constructed, the chronological split, the baseline comparison, and the replay. Close with a false-alert or missed-peak example, the operating limitation, and what a pilot would measure.
- Rehearse answers on why a naïve baseline is hard to beat, how future measurements were excluded, how the alert burden was measured, and how performance could change at a different plant.
- Confirm that all artifacts are permitted under the individual-entry rules and any organizer instructions on AI assistance or disclosure. [Official event listing](https://unstop.com/p/data-quest-2026-data-science-challenge-shri-guru-gobind-singhji-institute-of-engineering-and-technology-nanded-1807521?rstatus=1)
