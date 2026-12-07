"""Build a forecast-safe RapidMiner training table and benchmark alert rules."""

import argparse
import csv
import json
import math
import statistics
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path


INTERVAL = timedelta(minutes=15)
TRAIN_END = datetime(2018, 9, 1)
VALIDATION_END = datetime(2018, 11, 1)
INPUT = Path("data/Steel_industry_data.csv")
OUTPUT = Path("data/peak_warning_features.csv")
MAX_ALERTS_PER_DAY = 2


def load_readings(path=INPUT):
    with path.open(encoding="utf-8-sig", newline="") as source:
        pairs = sorted(
            (datetime.strptime(row["date"], "%d/%m/%Y %H:%M"), float(row["Usage_kWh"]))
            for row in csv.DictReader(source)
        )
    times, values = zip(*pairs)
    if any(b - a != INTERVAL for a, b in zip(times, times[1:])):
        raise ValueError("Expected a unique, continuous 15-minute timeline.")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Expected finite, nonnegative meter readings.")
    return times, values


def meter_features(time, usage, i):
    latest = usage[i]
    recent = usage[i - 15:i + 1]
    slot = time.hour * 4 + time.minute // 15
    phase = 2 * math.pi * slot / 96
    return {
        "quarter_hour": slot,
        "time_sin": math.sin(phase),
        "time_cos": math.cos(phase),
        "weekday": time.weekday(),
        "latest_kwh": latest,
        "lag_15m_kwh": usage[i - 1],
        "lag_30m_kwh": usage[i - 2],
        "mean_1h_kwh": sum(usage[i - 3:i + 1]) / 4,
        "same_slot_yesterday_kwh": usage[i - 96],
        "ramp_15m_kwh": latest - usage[i - 1],
        "ramp_1h_kwh": latest - usage[i - 4],
        "max_4h_kwh": max(recent),
        "std_4h_kwh": statistics.pstdev(recent),
        "mean_4h_kwh": statistics.fmean(recent),
    }


def build_period(times, usage, threshold, start, stop):
    # Only label events fully observable inside this evaluation period.
    starts = {
        i for i in range(max(1, start), stop - 2)
        if usage[i - 1] < threshold <= min(usage[i:i + 3])
    }
    rows = []
    # Each label looks ahead four readings, plus up to two for persistence.
    for i in range(max(96, start), stop - 6):
        if usage[i] >= threshold:
            continue  # The warning is issued only while the meter is below threshold.
        event = next((j for j in range(i + 1, i + 5) if j in starts), None)
        rows.append({
            "issue_time": times[i].isoformat(sep=" "),
            **meter_features(times[i], usage, i),
            "peak_within_hour": "yes" if event is not None else "no",
            "onset_time": times[event].isoformat(sep=" ") if event is not None else "",
        })
    eligible = {row["onset_time"] for row in rows if row["onset_time"]}
    return rows, eligible


def evaluate(rows, eligible, score_field, cutoff, days, *, trace=None, rolling_cap=None,
             reserve_cutoff=None):
    next_allowed = datetime.min
    alerts = 0
    matched = {}
    recent_alerts = deque()
    for row in rows:
        issue_time = datetime.fromisoformat(row["issue_time"])
        if issue_time < next_allowed or row[score_field] < cutoff:
            continue
        if rolling_cap is not None:
            while recent_alerts and issue_time - recent_alerts[0] >= timedelta(days=1):
                recent_alerts.popleft()
            if len(recent_alerts) >= rolling_cap:
                continue
            if (reserve_cutoff is not None and len(recent_alerts) == rolling_cap - 1
                    and row[score_field] < reserve_cutoff):
                continue
            recent_alerts.append(issue_time)
        alerts += 1
        next_allowed = issue_time + timedelta(hours=1)
        event = row["onset_time"]
        if event and event not in matched:
            matched[event] = int((datetime.fromisoformat(event) - issue_time).total_seconds() / 60)
        if trace is not None:
            trace.append({"issue_time": row["issue_time"], "onset_time": event,
                          "score": row[score_field], "latest_kwh": row["latest_kwh"]})

    hits = len(matched)
    return {
        "alerts": alerts,
        "events_detected": hits,
        "event_recall": round(hits / len(eligible), 4) if eligible else None,
        "alert_precision": round(hits / alerts, 4) if alerts else 0.0,
        "alerts_per_day": round(alerts / days, 4),
        "false_alerts_per_day": round((alerts - hits) / days, 4),
        "lead_minutes": {
            str(minutes): list(matched.values()).count(minutes)
            for minutes in (15, 30, 45, 60)
        },
    }


def select_cutoff(rows, eligible, score_field, days):
    scores = sorted({row[score_field] for row in rows})
    candidates = {scores[math.floor((len(scores) - 1) * i / 100)] for i in range(101)}
    candidates.add(math.nextafter(scores[-1], math.inf))
    results = [(cutoff, evaluate(rows, eligible, score_field, cutoff, days)) for cutoff in candidates]
    feasible = [(cutoff, metrics) for cutoff, metrics in results
                if metrics["alerts"] <= MAX_ALERTS_PER_DAY * days]
    cutoff, _ = max(feasible, key=lambda item: (
        item[1]["events_detected"], -item[1]["alerts"], item[0]
    ))
    return cutoff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Export train and validation rows.")
    args = parser.parse_args()
    times, usage = load_readings()
    train_stop = times.index(TRAIN_END)
    validation_stop = times.index(VALIDATION_END)
    train_values = sorted(usage[:train_stop])
    threshold = train_values[math.ceil(len(train_values) * 0.95) - 1]
    train, train_events = build_period(times, usage, threshold, 0, train_stop)
    validation, validation_events = build_period(times, usage, threshold, train_stop, validation_stop)
    train_days = (TRAIN_END - times[0]).days
    validation_days = (VALIDATION_END - TRAIN_END).days
    benchmarks = {}
    for score in ("latest_kwh", "ramp_15m_kwh"):
        cutoff = select_cutoff(train, train_events, score, train_days)
        benchmarks[score] = {
            "train_selected_cutoff": cutoff,
            "validation": evaluate(validation, validation_events, score, cutoff, validation_days),
        }
    print(json.dumps({
        "training_peak_threshold_kwh": threshold,
        "training_rows": len(train),
        "training_eligible_events": len(train_events),
        "validation_rows": len(validation),
        "validation_eligible_events": len(validation_events),
        "validation_days": validation_days,
        "training_alert_budget_per_day": MAX_ALERTS_PER_DAY,
        "benchmarks": benchmarks,
    }, indent=2))
    if args.export:
        with OUTPUT.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=["split", *train[0]])
            writer.writeheader()
            for split, rows in (("train", train), ("validation", validation)):
                writer.writerows({"split": split, **row} for row in rows)


if __name__ == "__main__":
    main()
