"""Render the unified self-contained Command Center HTML from all evaluated artifacts."""

import json
from pathlib import Path


def _optional_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    results_dir = Path("results")
    payload = {
        "advanced": json.loads((results_dir / "advanced_evaluation.json").read_text(encoding="utf-8")),
        "audit": json.loads((results_dir / "false_alert_audit.json").read_text(encoding="utf-8")),
        "rapidminer_holdout": json.loads((results_dir / "rapidminer_evaluation.json").read_text(encoding="utf-8")),
        "native_wf": json.loads((results_dir / "native_lead_time.json").read_text(encoding="utf-8")),
        "strict_wf": json.loads((results_dir / "strict_alert_evaluation.json").read_text(encoding="utf-8")),
        "dispatch": _optional_json(results_dir / "dispatch_simulation.json"),
        "aci": _optional_json(results_dir / "conformal_aci.json"),
        "verification": _optional_json(results_dir / "verification_report.json"),
        "tcn": _optional_json(results_dir / "tcn_summary.json"),
        "pure_rm": _optional_json(results_dir / "pure_rapidminer_e2e.json"),
        "rm_v4": _optional_json(results_dir / "rapidminer_v4_summary.json"),
        "patch_v4": _optional_json(results_dir / "patch_transformer_summary.json"),
        "quad_v4": _optional_json(results_dir / "quad_paradigm_v4.json"),
        "bess_twin": _optional_json(results_dir / "bess_grid_twin.json"),
        "xai": _optional_json(results_dir / "counterfactual_xai.json"),
        "hmm": _optional_json(results_dir / "hmm_metallurgy.json"),
        "causal": _optional_json(results_dir / "causal_discovery.json"),
        "rm_v5": _optional_json(results_dir / "rapidminer_v5_unsupervised.json"),
        "ssm_v5": _optional_json(results_dir / "ssm_v5_summary.json"),
        "penta_v5": _optional_json(results_dir / "penta_paradigm_v5.json"),
        "crc": _optional_json(results_dir / "conformal_risk_control.json"),
        "cvar_mpc": _optional_json(results_dir / "smart_grid_cvar_mpc.json"),
        "edge": _optional_json(results_dir / "edge_latency_benchmark.json"),
    }
    template = Path("command_center_template.html").read_text(encoding="utf-8")
    out_path = results_dir / "command_center.html"
    out_path.write_text(
        template.replace("/* COMMAND_CENTER_DATA */", json.dumps(payload)),
        encoding="utf-8",
    )
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
