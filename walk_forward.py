"""Evaluate lead-aware alert policies on six chronological development folds."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from peak_warning import build_period, evaluate, load_readings, select_cutoff
from train_peak_warning import attach_scores, choose_policy, design_matrix, labels


MONTHS = range(5, 11)
ALERTS_PER_DAY = 1.4


def days_between(start, stop):
    return (stop - start).days


def new_model():
    return HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=2, early_stopping=False, random_state=42,
    )


def lead_labels(rows):
    return np.asarray([
        int((datetime.fromisoformat(row["onset_time"]) -
             datetime.fromisoformat(row["issue_time"])).total_seconds() / 60)
        if row["onset_time"] else 0 for row in rows
    ])


def lead_score(model, rows):
    """Give more decision weight to a warning with at least 30 minutes' notice."""
    probabilities = model.predict_proba(design_matrix(rows))
    weight = {0: 0.0, 15: 0.35, 30: 1.0, 45: 1.0, 60: 1.0}
    return probabilities @ np.asarray([weight[int(lead)] for lead in model.classes_])


def fold_periods(times, usage, month):
    calibration_start = datetime(2018, month - 1, 1)
    scoring_start = datetime(2018, month, 1)
    scoring_end = datetime(2018, month + 1, 1)
    train_stop, calib_stop, score_stop = (
        times.index(value) for value in (calibration_start, scoring_start, scoring_end)
    )
    threshold = float(np.quantile(usage[:train_stop], 0.95, method="inverted_cdf"))
    train, training_events = build_period(times, usage, threshold, 0, train_stop)
    calib, calibration_events = build_period(times, usage, threshold, train_stop, calib_stop)
    score, score_events = build_period(times, usage, threshold, calib_stop, score_stop)
    return (
        (train, training_events, times[0], calibration_start),
        (calib, calibration_events, calibration_start, scoring_start),
        (score, score_events, scoring_start, scoring_end),
        threshold,
    )


def test_month(times, usage, month, *, native_lead_score=None):
    training, calibration, scoring, threshold = fold_periods(times, usage, month)
    train, training_events, first_time, calibration_start = training
    calib, calibration_events, _, scoring_start = calibration
    score, score_events, _, scoring_end = scoring
    train_days = days_between(first_time, calibration_start)
    calibration_days = days_between(calibration_start, scoring_start)
    scoring_days = days_between(scoring_start, scoring_end)

    # Keep this training-only heuristic consistent with the competition baseline.
    baseline = select_cutoff(train, training_events, "ramp_15m_kwh", train_days)
    budget = int(calibration_days * ALERTS_PER_DAY)
    # Also compare all learned scores with heuristic scores under the same calibration policy.
    scores = {"original_sudden_rise": ("ramp_15m_kwh", baseline)}
    binary = new_model().fit(design_matrix(train), labels(train))
    multiclass = None if native_lead_score else new_model().fit(design_matrix(train), lead_labels(train))
    for split, rows in (("calibration", calib), ("score", score)):
        attach_scores(rows, "binary", binary.predict_proba(design_matrix(rows))[:, 1])
        probabilities = (native_lead_score(month, split, rows) if native_lead_score
                         else lead_score(multiclass, rows))
        attach_scores(rows, "lead_aware", probabilities)
    for name in ("ramp_15m_kwh", "binary", "lead_aware"):
        cutoff, _ = choose_policy(calib, calibration_events, name, calibration_days, budget)
        scores[name] = name, float(cutoff)
    scores["lead_aware_capped"] = scores["lead_aware"]
    scores["lead_aware_reserved"] = scores["lead_aware"]
    chosen_cutoff = scores["lead_aware"][1]
    calibration_alerts = []
    evaluate(calib, calibration_events, "lead_aware", chosen_cutoff, calibration_days,
             trace=calibration_alerts)
    reserve = (float(np.quantile([alert["score"] for alert in calibration_alerts], 0.75))
               if calibration_alerts else chosen_cutoff)

    return {
        "month": scoring_start.strftime("%Y-%m"), "days": scoring_days,
        "eligible_events": len(score_events), "calibration_events": len(calibration_events),
        "training_peak_kwh": threshold, "calibration_alert_cap": budget,
        "reserve_cutoff": reserve,
        "policies": {
            name: {"cutoff": cutoff, **evaluate(
                score, score_events, field, cutoff, scoring_days,
                rolling_cap=2 if name in ("lead_aware_capped", "lead_aware_reserved") else None,
                reserve_cutoff=reserve if name == "lead_aware_reserved" else None,
            )}
            for name, (field, cutoff) in scores.items()
        },
    }


def aggregate(folds):
    events = sum(fold["eligible_events"] for fold in folds)
    days = sum(fold["days"] for fold in folds)
    summary = {}
    for name in folds[0]["policies"]:
        outcomes = [fold["policies"][name] for fold in folds]
        alerts = sum(item["alerts"] for item in outcomes)
        hits = sum(item["events_detected"] for item in outcomes)
        early = sum(sum(item["lead_minutes"][str(minutes)] for minutes in (30, 45, 60))
                    for item in outcomes)
        summary[name] = {
            "events_detected": hits, "eligible_events": events, "early_hits": early,
            "alerts": alerts, "false_alerts": alerts - hits,
            "precision": round(hits / alerts, 4) if alerts else 0.0,
            "false_alerts_per_day": round((alerts - hits) / days, 4),
        }
    return summary


def main():
    times, usage = load_readings()
    folds = [test_month(times, usage, month) for month in MONTHS]
    report = {"folds": folds, "totals": aggregate(folds)}
    output = Path("results/walk_forward.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
