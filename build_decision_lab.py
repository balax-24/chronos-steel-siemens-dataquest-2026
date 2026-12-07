"""Render the historical decision analysis with embedded RapidMiner results."""
import json
from pathlib import Path

report = json.loads(Path("results/native_lead_time.json").read_text(encoding="utf-8"))
template = Path("decision_lab_template.html").read_text(encoding="utf-8")
Path("results/decision_lab.html").write_text(template.replace("FOLD_DATA", json.dumps(report["folds"])), encoding="utf-8")
