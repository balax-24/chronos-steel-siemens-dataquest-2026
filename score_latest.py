"""Score the latest reading in a CSV containing recent meter history."""

import argparse
import json
from pathlib import Path

from joblib import load

from advanced_pipeline import build_feature_matrix, load_telemetry, score_ensemble
from peak_warning import load_readings, meter_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meter_csv", type=Path, help="CSV with date, Usage_kWh, and optional telemetry columns.")
    parser.add_argument("--advanced", action="store_true", help="Use the 64-feature Chronos-Steel multi-task tiered ensemble.")
    args = parser.parse_args()
    if args.advanced:
        times, usage, telemetry = load_telemetry(args.meter_csv)
        if len(times) < 97:
            parser.error("At least 97 consecutive quarter-hour readings are required.")
        artifact = load(Path("results/advanced_model.joblib"))
        latest = usage[-1]
        eligible = latest < artifact["peak_threshold"]
        score = None
        q80_floor = None
        tier = "already_above_peak_threshold"
        mat = build_feature_matrix(
            times, usage, telemetry, prior_tables=artifact.get("prior_tables")
        )
        if eligible:
            scores, parts = score_ensemble(artifact["models"], mat[-1:], artifact["peak_threshold"])
            score = float(scores[0])
            q80_floor = float(parts["q80_kwh"][0])
            tiers = artifact["tiers"]
            if score >= tiers["tier1_actionable"]:
                tier = "tier1_actionable_alarm"
            elif score >= tiers["tier2_balanced"]:
                tier = "tier2_balanced_alert"
            elif score >= tiers["tier3_early_watch"]:
                tier = "tier3_early_watch"
            else:
                tier = "below_warning_cutoff"
        print(json.dumps({
            "issue_time": times[-1].isoformat(sep=" "), "latest_kwh": latest,
            "apparent_power_kva": round(float(telemetry["s_kva"][-1]), 2),
            "lagging_power_factor": round(float(telemetry["lag_pf"][-1]), 2),
            "state": tier, "consensus_score": score,
            "q80_sustained_floor_kwh": q80_floor,
            "tier_cutoffs": artifact["tiers"], "peak_cutoff_kwh": artifact["peak_threshold"],
        }, indent=2))
        return

    times, usage = load_readings(args.meter_csv)
    if len(times) < 97:
        parser.error("At least 97 consecutive quarter-hour readings are required.")
    artifact = load(Path("results/warning_model.joblib"))
    latest = usage[-1]
    eligible = latest < artifact["peak_threshold"]
    score = None
    if eligible:
        values = meter_features(times[-1], usage, len(times) - 1)
        score = float(artifact["model"].predict_proba([[values[name] for name in artifact["features"]]])[0, 1])
    state = ("already_above_peak_threshold" if not eligible else
             "warning_candidate" if score >= artifact["warning_threshold"] else "below_warning_cutoff")
    print(json.dumps({"issue_time": times[-1].isoformat(sep=" "), "latest_kwh": latest,
                      "state": state, "score": score, "warning_cutoff": artifact["warning_threshold"],
                      "peak_cutoff_kwh": artifact["peak_threshold"]}, indent=2))


if __name__ == "__main__":
    main()
