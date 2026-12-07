"""Render the native multiclass example and evaluation as a standalone demo."""

import json
from html import escape
from pathlib import Path


POLICIES = {
    "original_sudden_rise": "Sudden-rise baseline",
    "ramp_15m_kwh": "Sudden rise, matched calibration",
    "binary": "Binary model, Python reference",
    "lead_aware": "Native lead-time model",
    "lead_aware_capped": "Native lead time, two-alert cap",
    "lead_aware_reserved": "Native lead time, reserved slot",
}
LEADS = {"none": "No peak within an hour", "m15": "15 min", "m30": "30 min",
         "m45": "45 min", "m60": "60 min"}


def report_rows(totals):
    for key, name in POLICIES.items():
        performance = totals[key]
        caught = f'{performance["events_detected"]}/{performance["eligible_events"]}'
        yield (f"<tr><th scope='row'>{name}</th><td>{caught}</td>"
               f'<td>{performance["early_hits"]}</td><td>{performance["false_alerts_per_day"]:.2f}</td></tr>')


def example_panel(case):
    if case is None:
        return "<p>The policy produced no confirmed early-warning case in these folds.</p>"
    probabilities = []
    for key, label in LEADS.items():
        percent = case["probabilities"][key] * 100
        probabilities.append(f"<div><span>{label}</span><meter min='0' max='100' value='{percent:.4f}' "
                             f"aria-label='{label}'></meter><b>{percent:.1f}%</b></div>")
    return f"""
        <p><strong>Issue time</strong> {escape(case["issue_time"])} &middot;
        <strong>Latest reading</strong> {case["latest_kwh"]:.2f} kWh &middot;
        <strong>Peak threshold</strong> {case["peak_threshold_kwh"]:.2f} kWh</p>
        <p>The weighted warning score was {case["score"]:.4f}, above the cutoff of {case["cutoff"]:.4f}.</p>
        <div class="probabilities">{''.join(probabilities)}</div>
        <details><summary>Reveal the next hour</summary><p>The observed peak began at
        {escape(case["onset_time"])}. This warning gave the operator
        <strong>{case["lead_minutes"]} minutes</strong> of lead time.</p></details>
    """


def main():
    directory = Path("results")
    report = json.loads((directory / "native_lead_time.json").read_text(encoding="utf-8"))
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Steel plant peak warning · Lead-time model</title>
<style>
*{{box-sizing:border-box}}
body{{background:#10191d;color:#eef3f3;margin:0;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:960px;margin:auto;padding:clamp(20px,5vw,60px)}}
h1{{font-size:clamp(34px,7vw,66px);line-height:1.05;margin:.25em 0}}
section{{margin-top:24px;padding:clamp(14px,4vw,27px);background:#17252b;border:1px solid #34505a;border-radius:14px}}
p{{color:#bcd0d5}} h2{{margin-top:0}}
.probabilities div{{display:grid;grid-template-columns:minmax(115px,190px) 1fr 58px;align-items:center;gap:8px}}
meter{{width:100%;height:24px;accent-color:#91efc8}}
details{{margin-top:16px}} summary{{color:#91efc8;cursor:pointer;font-weight:700}}
.scroll{{overflow:auto}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{padding:8px;text-align:left;border-bottom:1px solid #34505a;white-space:nowrap}}
</style>
</head>
<body><main>
<p>Siemens ICX AI Studio · Historical development replay</p>
<h1>When will the peak begin?</h1>
<p>The system forecasts the timing of a sustained electricity peak so a shift operator can review discretionary demand.</p>
<section><h2>Read the warning before revealing the outcome</h2>{example_panel(report["example_warning"])}</section>
<section><h2>May–October walk-forward evaluation</h2>
<p>Each month uses a model trained and calibrated on earlier dates. The alert limits are evaluated alongside event recall and useful lead time.</p>
<div class="scroll"><table><thead><tr><th>Policy</th><th>Peaks caught</th><th>30+ min early</th>
<th>False alerts/day</th></tr></thead><tbody>{''.join(report_rows(report["totals"]))}</tbody></table></div>
</section>
</main></body></html>
"""
    (directory / "native_lead_demo.html").write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
