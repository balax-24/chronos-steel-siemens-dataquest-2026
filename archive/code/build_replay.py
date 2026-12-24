"""Build a self-contained operator replay from the locked holdout evaluation."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from peak_warning import INTERVAL, load_readings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="Build the RapidMiner replay.")
    args = parser.parse_args()
    output = Path("results")
    report_name = "rapidminer_evaluation.json" if args.native else "evaluation.json"
    report = json.loads((output / report_name).read_text(encoding="utf-8"))
    times, usage = load_readings()
    readings = dict(zip(times, usage, strict=True))
    cases = []
    alerts = report["selected_alerts"]
    caught = [alert for alert in alerts if alert["onset_time"]]
    missed = sorted(set(report["holdout_events"]) - {alert["onset_time"] for alert in caught})
    examples = []
    if caught:
        alert = max(caught, key=lambda item: datetime.fromisoformat(item["onset_time"])
                    - datetime.fromisoformat(item["issue_time"]))
        examples.append(("Early warning", alert["issue_time"], alert["onset_time"], alert["score"]))
    false_alert = next((alert for alert in alerts if not alert["onset_time"]), None)
    if false_alert:
        examples.append(("False alert", false_alert["issue_time"], "", false_alert["score"]))
    if missed:
        issue = datetime.fromisoformat(missed[0]) - timedelta(minutes=30)
        examples.append(("Missed peak", issue.isoformat(sep=" "), missed[0], None))
    for title, issue_text, onset, score in examples:
        issue = datetime.fromisoformat(issue_text)
        samples = [
            {"time": time.strftime("%H:%M"), "value": readings[time]}
            for offset in range(-8, 9)
            if (time := issue + offset * INTERVAL) in readings
        ]
        cases.append({"title": title, "issue": issue_text, "onset": onset, "score": score, "samples": samples})
    payload = {
        "cases": cases, "threshold": report["training_peak_threshold_kwh"],
        "metrics": report["holdout"], "model": report["selected_model"],
        "events": report["holdout_eligible_events"],
        "engine": "Siemens ICX AI Studio" if args.native else "Python reference",
    }
    template = Path("replay_template.html").read_text(encoding="utf-8")
    filename = "rapidminer_replay.html" if args.native else "operator_replay.html"
    (output / filename).write_text(
        template.replace("/* REPLAY_DATA */", json.dumps(payload)), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
