"""Select an alert policy on the validation dates and evaluate it on the later dates."""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from peak_warning import TRAIN_END, VALIDATION_END, build_period, evaluate, load_readings, select_cutoff


FEATURES = (
    "time_sin", "time_cos", "weekday", "latest_kwh", "lag_15m_kwh",
    "lag_30m_kwh", "mean_1h_kwh", "same_slot_yesterday_kwh", "ramp_15m_kwh",
    "ramp_1h_kwh", "max_4h_kwh", "std_4h_kwh", "mean_4h_kwh",
)


def design_matrix(rows):
    return np.asarray([[row[feature] for feature in FEATURES] for row in rows])


def labels(rows):
    return np.asarray([row["peak_within_hour"] == "yes" for row in rows])


def attach_scores(rows, name, scores):
    for row, score in zip(rows, scores, strict=True):
        row[name] = float(score)


def choose_policy(rows, events, name, days, max_alerts):
    scores = [row[name] for row in rows]
    unique_scores = set(scores)
    candidates = (unique_scores if len(unique_scores) <= 151
                  else set(np.quantile(scores, np.linspace(0.80, 1, 151))))
    candidates.add(math.nextafter(max(scores), math.inf))
    options = [(cutoff, evaluate(rows, events, name, cutoff, days)) for cutoff in candidates]
    feasible = [(cutoff, result) for cutoff, result in options if result["alerts"] <= max_alerts]
    if not events:
        # With no observed peaks, calibrate volume without pretending to measure recall.
        return max(feasible, key=lambda pair: (pair[1]["alerts"], pair[0]))
    return max(feasible, key=lambda pair: (*policy_rank(pair[1]), pair[0]))


def policy_rank(metrics):
    early_hits = sum(metrics["lead_minutes"][str(minutes)] for minutes in (30, 45, 60))
    return metrics["events_detected"], early_hits, -metrics["alerts"]


def export_native(train, validation, test, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", validation), ("test", test)):
        with (destination / f"{name}.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=[*FEATURES, "peak_within_hour"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Run the locked policy on November–December.")
    args = parser.parse_args()
    times, usage = load_readings()
    train_end, validation_end = (times.index(date) for date in (TRAIN_END, VALIDATION_END))
    threshold = float(np.quantile(usage[:train_end], 0.95, method="inverted_cdf"))
    train, train_events = build_period(times, usage, threshold, 0, train_end)
    validation, validation_events = build_period(times, usage, threshold, train_end, validation_end)
    train_days = (TRAIN_END - times[0]).days
    validation_days = (VALIDATION_END - TRAIN_END).days

    cutoffs = {
        name: select_cutoff(train, train_events, name, train_days)
        for name in ("latest_kwh", "ramp_15m_kwh")
    }
    validation_results = {
        name: evaluate(validation, validation_events, name, cutoff, validation_days)
        for name, cutoff in cutoffs.items()
    }
    max_alerts = min(result["alerts"] for result in validation_results.values())
    candidates = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "boosted_trees": HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=2, early_stopping=False, random_state=42,
        ),
    }
    for name, model in candidates.items():
        model.fit(design_matrix(train), labels(train))
        probability = model.predict_proba(design_matrix(validation))[:, 1]
        attach_scores(validation, name, probability)
        cutoffs[name], validation_results[name] = choose_policy(
            validation, validation_events, name, validation_days, max_alerts
        )
        validation_results[name]["row_average_precision"] = float(
            average_precision_score(labels(validation), probability)
        )

    selected = max(candidates, key=lambda name: policy_rank(validation_results[name]))
    report = {
        "selected_model": selected, "training_peak_threshold_kwh": threshold,
        "validation_eligible_events": len(validation_events), "validation_alert_cap": max_alerts,
        "thresholds": cutoffs, "validation": validation_results,
        "scikit_learn_version": sklearn.__version__,
    }
    if args.holdout:
        test, test_events = build_period(times, usage, threshold, validation_end, len(times))
        test_days = (datetime(2019, 1, 1) - VALIDATION_END).days
        for name, model in candidates.items():
            attach_scores(test, name, model.predict_proba(design_matrix(test))[:, 1])
        alerts = []
        report["holdout_eligible_events"] = len(test_events)
        report["holdout"] = {
            name: evaluate(test, test_events, name, cutoff, test_days,
                           trace=alerts if name == selected else None)
            for name, cutoff in cutoffs.items()
        }
        report["holdout_events"] = sorted(test_events)
        report["selected_alerts"] = alerts
        directory = Path("results")
        directory.mkdir(exist_ok=True)
        (directory / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        dump({"model": candidates[selected], "features": FEATURES, "name": selected,
              "peak_threshold": threshold, "warning_threshold": float(cutoffs[selected])},
             directory / "warning_model.joblib", compress=3)
        export_native(train, validation, test, Path("rapidminer") / "inputs")

    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"selected_alerts", "holdout_events"}}, indent=2))


if __name__ == "__main__":
    main()
