"""Use a cutoff strictly above every negative calibration score."""
import json
import math
from pathlib import Path

from native_lead_time import read_native_scores
from peak_warning import evaluate, load_readings
from train_peak_warning import attach_scores
from walk_forward import MONTHS, fold_periods


def main():
    times, usage = load_readings()
    results = []
    for month in MONTHS:
        _, calibration, scoring, _ = fold_periods(times, usage, month)
        calib = calibration[0]
        scores = read_native_scores(month, "calibration", calib)
        cutoff = math.nextafter(max(score for score, row in zip(scores, calib, strict=True)
                                    if not row["onset_time"]), math.inf)
        rows, events, start, end = scoring
        attach_scores(rows, "native", read_native_scores(month, "score", rows))
        metrics = evaluate(rows, events, "native", cutoff, (end-start).days)
        results.append({"month": month, "cutoff": cutoff, "events": len(events),
                        "hits": metrics["events_detected"], "alerts": metrics["alerts"],
                        "false_alerts": metrics["alerts"]-metrics["events_detected"]})
    path = Path("results/strict_alert_evaluation.json")
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(results)
    print({key:sum(r[key] for r in results) for key in ("events","hits","alerts","false_alerts")})


if __name__ == "__main__":
    main()
