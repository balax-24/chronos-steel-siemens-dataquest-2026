"""Compare warnings for the same peak and check sensitivity to individual months."""

import json
from pathlib import Path

from native_lead_time import read_native_scores
from peak_warning import evaluate, load_readings
from train_peak_warning import attach_scores
from walk_forward import fold_periods


def main():
    directory = Path("results")
    original = json.loads((directory / "native_lead_time.json").read_text(encoding="utf-8"))
    times, usage = load_readings()
    pairs = []
    monthly = []
    combined = []
    for fold in original["folds"]:
        month = int(fold["month"][-2:])
        _, _, scoring, _ = fold_periods(times, usage, month)
        rows, events, _, _ = scoring
        attach_scores(rows, "lead_aware", read_native_scores(month, "score", rows))
        hits = []
        false_counts = []
        for policy, field in (("original_sudden_rise", "ramp_15m_kwh"), ("lead_aware", "lead_aware")):
            recorded = fold["policies"][policy]
            trace = []
            result = evaluate(rows, events, field, recorded["cutoff"], fold["days"], trace=trace)
            assert result["events_detected"] == recorded["events_detected"]
            assert result["alerts"] == recorded["alerts"]
            hits.append({item["onset_time"]: item["issue_time"] for item in trace if item["onset_time"]})
            false_counts.append(result["alerts"] - result["events_detected"])
        baseline, native = hits
        native_cutoff = fold["policies"]["lead_aware"]["cutoff"]
        ramp_cutoff = fold["policies"]["original_sudden_rise"]["cutoff"]
        for row in rows:
            row["combined"] = float(row["lead_aware"] >= native_cutoff or row["ramp_15m_kwh"] >= ramp_cutoff)
        combined.append(evaluate(rows, events, "combined", 1, fold["days"]))
        for event in sorted(events):
            pairs.append({"onset": event, "baseline_warning": baseline.get(event),
                          "native_warning": native.get(event)})
        monthly.append((fold["month"], len(native) - len(baseline), false_counts[0] - false_counts[1]))
    extra = sum(item[1] for item in monthly)
    fewer = sum(item[2] for item in monthly)
    report = {"paired_events": pairs, "combined_policy": {
        "events_detected": sum(item["events_detected"] for item in combined),
        "alerts": sum(item["alerts"] for item in combined),
        "months": combined,
    }, "leave_one_month_out": [
        {"omitted": month, "extra_peaks_caught": extra - gain, "false_alerts_avoided": fewer - saved}
        for month, gain, saved in monthly
    ]}
    (directory / "paired_event_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for native, baseline in ((True, True), (True, False), (False, True), (False, False)):
        print(native, baseline, sum(bool(p["native_warning"]) == native and
                                    bool(p["baseline_warning"]) == baseline for p in pairs))
    print(report["leave_one_month_out"])
    print("Combined policy:", report["combined_policy"]["events_detected"], "hits from",
          report["combined_policy"]["alerts"], "alerts")


if __name__ == "__main__":
    main()
