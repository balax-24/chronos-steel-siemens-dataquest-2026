# Data Quest 2026 — Steel plant peak-load warning

**Provisional theme:** Energy

Can a plant operator use meter history and the calendar to spot unusually high electricity consumption 15 minutes ahead? Build the workflow in Siemens ICX RapidMiner. The prototype should show the forecast in kWh and flag intervals that warrant an operator's attention.

## Data

`data/Steel_industry_data.csv` is the original UCI Steel Industry Energy Consumption CSV. The source describes a steel facility in Gwangyang, South Korea. The local file contains 35,040 records.

Source: Sathishkumar V E, Changsun Shin, and Yongyun Cho. [Steel Industry Energy Consumption](https://doi.org/10.24432/C52G8C), UCI Machine Learning Repository (2023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## First RapidMiner experiment

1. Import the CSV, parse `date` as `dd/MM/yyyy HH:mm`, sort chronologically, and check for duplicate timestamps and gaps before generating lags.
2. For prediction time `t`, set the regression target to `Usage_kWh` at `t + 15 minutes`. Use the latest observed reading at `t`, earlier readings, and calendar features known in advance. Exclude target-interval meter-derived fields such as reactive power and CO₂, and omit `Load_Type` unless its availability at prediction time is established.
3. Split by target timestamp into chronological train, validation, and test blocks. Compare a RapidMiner regression model with the latest-reading and same-time-yesterday baselines. Tune on validation data and report test MAE and RMSE in kWh.
4. Set an initial alert threshold at the training set's 95th percentile of interval consumption. On held-out data, measure peak-alert precision and recall and review one week of actual readings, forecasts, and missed alerts.

The data comes from one facility. Evaluate forecasting and alert performance on that site's historical data. Estimating savings would require additional operating and tariff data.

## Contest details to verify

The Dec 21 clarification session is an opportunity to verify permitted data sources and assistance, submission formats, and scoring. The listing names Siemens ICX RapidMiner as the project platform and gives Dec 31, 2026 at 11:59 PM IST as the submission deadline. [Unstop listing](https://unstop.com/p/data-quest-2026-data-science-challenge-shri-guru-gobind-singhji-institute-of-engineering-and-technology-nanded-1807521?rstatus=1)
