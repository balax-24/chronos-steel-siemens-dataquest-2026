"""Evaluate native AI Studio scores with the same chronological alert policy."""

import csv
import json
import math
from datetime import datetime
from pathlib import Path

from peak_warning import TRAIN_END, VALIDATION_END, build_period, evaluate, load_readings
from train_peak_warning import FEATURES, attach_scores, choose_policy, policy_rank


def read_scores(path, source_rows):
    with path.open(encoding="utf-8-sig", newline="") as source:
        native_rows = list(csv.DictReader(source))
    scores = []
    for row, expected in zip(native_rows, source_rows, strict=True):
        if any(not math.isclose(float(row[feature]), expected[feature],
                                rel_tol=1e-5, abs_tol=1e-7) for feature in FEATURES):
            raise ValueError(f"RapidMiner export does not align with input rows: {path}")
        score = float(row["confidence(yes)"])
        if not 0 <= score <= 1:
            raise ValueError(f"Invalid positive-class score in {path}")
        scores.append(score)
    return scores


def main():
    directory = Path("results")
    reference = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    times, usage = load_readings()
    train_end = times.index(TRAIN_END)
    validation_end = times.index(VALIDATION_END)
    threshold = reference["training_peak_threshold_kwh"]
    validation, validation_events = build_period(times, usage, threshold, train_end, validation_end)
    test, test_events = build_period(times, usage, threshold, validation_end, len(times))
    validation_days = (VALIDATION_END - TRAIN_END).days
    test_days = (datetime(2019, 1, 1) - VALIDATION_END).days
    report = {"validation_eligible_events": len(validation_events),
              "holdout_eligible_events": len(test_events), "thresholds": {}, "validation": {},
              "training_peak_threshold_kwh": threshold}
    for name in ("logistic", "boosted"):
        scores = read_scores(Path("rapidminer") / f"{name}_validation_scores.csv", validation)
        attach_scores(validation, name, scores)
        cutoff, metrics = choose_policy(validation, validation_events, name, validation_days,
                                        reference["validation_alert_cap"])
        report["thresholds"][name] = float(cutoff)
        report["validation"][name] = metrics
    report["selected_model"] = max(report["validation"], key=lambda key: policy_rank(report["validation"][key]))
    report["holdout"] = {key: reference["holdout"][key] for key in ("latest_kwh", "ramp_15m_kwh")}
    trace = []
    for name in ("logistic", "boosted"):
        scores = read_scores(Path("rapidminer") / f"{name}_test_scores.csv", test)
        attach_scores(test, name, scores)
        report["holdout"][name] = evaluate(
            test, test_events, name, report["thresholds"][name], test_days,
            trace=trace if name == report["selected_model"] else None,
        )
    report["holdout_events"] = sorted(test_events)
    report["selected_alerts"] = trace
    document = json.dumps(report, indent=2)
    (directory / "rapidminer_evaluation.json").write_text(document + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"selected_alerts", "holdout_events"}}, indent=2))


if __name__ == "__main__":
    main()
