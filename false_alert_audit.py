"""Audit false alerts, near-threshold spikes, shutdown errors, and strict-cutoff failure."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from native_lead_time import read_native_scores
from peak_warning import TRAIN_END, VALIDATION_END, build_period, evaluate, load_readings
from train_peak_warning import attach_scores
from walk_forward import fold_periods


def main():
    times, usage = load_readings()
    u = np.asarray(usage, dtype=float)
    t_to_i = {t: idx for idx, t in enumerate(times)}

    # 1. Anatomy of Native Lead-Time False Alerts (May-Oct 2018)
    native_report = json.loads(Path("results/native_lead_time.json").read_text(encoding="utf-8"))
    wf_fa_details = []
    wf_tp_count = 0
    for fold in native_report["folds"]:
        month = int(fold["month"][-2:])
        _, _, scoring, thresh = fold_periods(times, usage, month)
        rows, events, _, _ = scoring
        attach_scores(rows, "lead_aware", read_native_scores(month, "score", rows))
        trace = []
        evaluate(rows, events, "lead_aware", fold["policies"]["lead_aware"]["cutoff"], fold["days"], trace=trace)
        for item in trace:
            if item["onset_time"]:
                wf_tp_count += 1
                continue
            i = t_to_i[datetime.fromisoformat(item["issue_time"])]
            next_4 = u[i + 1:i + 5]
            max_24h = float(u[max(0, i - 95):i + 1].max())
            wf_fa_details.append({
                "issue_time": item["issue_time"],
                "latest_kwh": float(u[i]),
                "next_1h_max_kwh": float(next_4.max()),
                "threshold_kwh": float(thresh),
                "max_24h_kwh": max_24h,
                "crossed_threshold_transiently": bool(next_4.max() >= thresh),
                "near_peak_90kwh": bool(next_4.max() >= 90.0),
                "quiet_under_60kwh": bool(next_4.max() < 60.0),
                "idle_shutdown_regime": bool(max_24h < 25.0 and u[i] < 10.0),
            })

    # 2. Anatomy of Locked Holdout False Alerts (Nov-Dec 2018) in Python & RapidMiner
    eval_report = json.loads(Path("results/evaluation.json").read_text(encoding="utf-8"))
    rm_report = json.loads(Path("results/rapidminer_evaluation.json").read_text(encoding="utf-8"))
    holdout_audit = {}
    for label, rep in (("python_boosted", eval_report), ("rapidminer_logistic", rm_report)):
        alerts = rep["selected_alerts"]
        fas = [a for a in alerts if not a["onset_time"]]
        shutdown_fas = 0
        idle_4h_fas = 0
        dec_holiday_fas = 0
        transient_crossings = 0
        near_90 = 0
        for a in fas:
            i = t_to_i[datetime.fromisoformat(a["issue_time"])]
            next_4 = u[i + 1:i + 5]
            max_4h = float(u[max(0, i - 15):i + 1].max())
            max_24h = float(u[max(0, i - 95):i + 1].max())
            if max_24h < 25.0 and u[i] < 10.0:
                shutdown_fas += 1
            if max_4h < 15.0:
                idle_4h_fas += 1
            if a["issue_time"] >= "2018-12-20":
                dec_holiday_fas += 1
            if next_4.max() >= rep["training_peak_threshold_kwh"]:
                transient_crossings += 1
            if next_4.max() >= 90.0:
                near_90 += 1
        holdout_audit[label] = {
            "total_alerts": len(alerts),
            "events_detected": len(alerts) - len(fas),
            "false_alerts": len(fas),
            "shutdown_regime_false_alerts": shutdown_fas,
            "idle_4h_false_alerts": idle_4h_fas,
            "dec20_31_holiday_false_alerts": dec_holiday_fas,
            "transient_threshold_crossings": transient_crossings,
            "near_peak_90kwh": near_90,
        }

    # 3. Strict max-negative cutoff audit
    strict_rows = json.loads(Path("results/strict_alert_evaluation.json").read_text(encoding="utf-8"))
    strict_totals = {
        key: sum(r[key] for r in strict_rows)
        for key in ("events", "hits", "alerts", "false_alerts")
    }

    # 4. Transient spikes in Nov-Dec without 3-step onset
    val_end = times.index(VALIDATION_END)
    thresh = eval_report["training_peak_threshold_kwh"]
    test_rows, _ = build_period(times, usage, thresh, val_end, len(times))
    transient_rows = sum(
        1 for r in test_rows
        if not r["onset_time"]
        and u[t_to_i[datetime.fromisoformat(r["issue_time"])] + 1 : t_to_i[datetime.fromisoformat(r["issue_time"])] + 5].max() >= thresh
    )

    next_max_arr = np.asarray([d["next_1h_max_kwh"] for d in wf_fa_details])
    report = {
        "walk_forward_native_lead_time": {
            "true_positives": wf_tp_count,
            "false_alerts": len(wf_fa_details),
            "crossed_threshold_transiently": sum(1 for d in wf_fa_details if d["crossed_threshold_transiently"]),
            "near_peak_90kwh": sum(1 for d in wf_fa_details if d["near_peak_90kwh"]),
            "quiet_under_60kwh": sum(1 for d in wf_fa_details if d["quiet_under_60kwh"]),
            "idle_shutdown_regime": sum(1 for d in wf_fa_details if d["idle_shutdown_regime"]),
            "next_1h_max_median_kwh": round(float(np.median(next_max_arr)), 2),
            "next_1h_max_q25_kwh": round(float(np.quantile(next_max_arr, 0.25)), 2),
            "next_1h_max_q75_kwh": round(float(np.quantile(next_max_arr, 0.75)), 2),
        },
        "holdout_false_alert_anatomy": holdout_audit,
        "holdout_transient_spike_rows": transient_rows,
        "holdout_below_threshold_rows": len(test_rows),
        "strict_max_negative_cutoff": {
            "monthly": strict_rows,
            "totals": strict_totals,
        },
    }
    Path("results/false_alert_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "strict_max_negative_cutoff"}, indent=2))
    print("Strict cutoff totals:", strict_totals)


if __name__ == "__main__":
    main()
