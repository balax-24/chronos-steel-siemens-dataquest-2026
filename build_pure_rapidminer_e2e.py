"""Build and execute a 100% pure zero-Python end-to-end Siemens RapidMiner AI Studio 2609.0.2
workflow (`00_pure_rapidminer_end_to_end.rmp`) from raw `data/Steel_industry_data.csv`.

Every step — CSV ingest, date parsing, chronological sort, past time-series lagging,
sustained-peak 3-slot label construction, AC phasor & tap-dip feature generation, strict
chronological Jan-Aug / Sep-Oct / Nov-Dec splitting, H2O GBT & Parallel Random Forest training,
and holdout scoring — executes 100% natively inside RapidMiner AI Studio operators.
"""

import csv
import json
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from build_native_suite import add_function_list, win_path
from build_rapidminer import connect, operator, place
from peak_warning import TRAIN_END, VALIDATION_END, build_period, evaluate, load_readings
from run_native_rapidminer_64 import run_rmp_process
from train_peak_warning import attach_scores


LAYOUT = [
    ["Read Raw Steel CSV", "Parse Timestamp", "Sort Chronologically", "Lag U1", "Lag U2", "Lag U3", "Lag U4", "Lag U8"],
    ["Lag U96", "Lag Q1", "Lag PF1", "Lead U1", "Lead U2", "Lead U3", "Lead U4", "Lead U5"],
    ["Lead U6", "Derive Physics Features & Label", "Filter Eligible Rows", "Select Strictly Causal Columns", "Set Roles", "Multiply Clean Data"],
    ["Split Train Jan-Aug", "Clean Train", "Mul Train", "Pure GBT Fit", "Pure GBT MulMod", "Pure GBT Apply Val", "Pure GBT Write Val"],
    ["Split Val Sep-Oct", "Clean Val", "Mul Val", None, None, "Pure GBT Apply Test", "Pure GBT Write Test"],
    ["Split Test Nov-Dec", "Clean Test", "Mul Test", "Pure RF Fit", "Pure RF MulMod", "Pure RF Apply Val", "Pure RF Write Val"],
    [None, None, None, None, None, "Pure RF Apply Test", "Pure RF Write Test"],
]


def _lag_op(graph, name, attr, lag_val):
    op = operator(
        graph, name, "time_series:lag_series_with_default_lag",
        attribute_filter_type="single",
        attribute=attr,
        overwrite_attributes="false",
        extend_exampleset="false",
        add_default_lag="true",
        default_lag=str(lag_val),
    )
    return op


def _filter_expr(graph, name, expr):
    return operator(
        graph, name, "filter_examples",
        condition_class="expression",
        parameter_expression=expr,
    )


def build_pure_e2e_rmp(suite_dir: Path, raw_csv: Path) -> Path:
    root = ET.Element("process", version="12.2.2")
    main_op = operator(root, "Stage 0 - 100% Pure Native RapidMiner End-to-End Pipeline", "process")
    graph = ET.SubElement(main_op, "process", expanded="true")

    # 1. Read raw CSV (UTF-8 auto-strips BOM), parse dd/MM/yyyy HH:mm, and sort strictly ascending
    operator(
        graph, "Read Raw Steel CSV", "read_csv",
        csv_file=win_path(raw_csv), column_separators=",", use_header_row="true",
        encoding="UTF-8",
    )
    operator(
        graph, "Parse Timestamp", "nominal_to_date",
        attribute_name="date",
        date_type="date_time",
        date_format="dd/MM/yyyy HH:mm",
        keep_old_attribute="false",
    )
    operator(
        graph, "Sort Chronologically", "sort",
        attribute_name="date",
        sorting_direction="increasing",
    )
    connect(graph, "Read Raw Steel CSV", "output", "Parse Timestamp", "example set input")
    connect(graph, "Parse Timestamp", "example set output", "Sort Chronologically", "example set input")

    # 2. Chain native RapidMiner Time-Series Lag operators (past lags strictly <= t, plus future leads ONLY for label!)
    lag_specs = [
        ("Lag U1", "Usage_kWh", 1),
        ("Lag U2", "Usage_kWh", 2),
        ("Lag U3", "Usage_kWh", 3),
        ("Lag U4", "Usage_kWh", 4),
        ("Lag U8", "Usage_kWh", 8),
        ("Lag U96", "Usage_kWh", 96),
        ("Lag Q1", "Lagging_Current_Reactive.Power_kVarh", 1),
        ("Lag PF1", "Lagging_Current_Power_Factor", 1),
        # Negative lags strictly to construct 3-slot sustained future label (dropped before modeling!)
        ("Lead U1", "Usage_kWh", -1),
        ("Lead U2", "Usage_kWh", -2),
        ("Lead U3", "Usage_kWh", -3),
        ("Lead U4", "Usage_kWh", -4),
        ("Lead U5", "Usage_kWh", -5),
        ("Lead U6", "Usage_kWh", -6),
    ]
    prev_op, prev_port = "Sort Chronologically", "example set output"
    for op_name, attr, lag_val in lag_specs:
        _lag_op(graph, op_name, attr, lag_val)
        connect(graph, prev_op, prev_port, op_name, "example set input")
        prev_op, prev_port = op_name, "example set output"

    # 3. Derive strictly causal physics features + exact sustained 45-min peak onset label natively in RapidMiner
    gen = operator(graph, "Derive Physics Features & Label", "blending:generate_columns")
    T = "102.02"
    add_function_list(gen, {
        # Strictly causal shift harmonics & overtime weekend flag
        "time_sin": "sin(2 * pi * NSM / 86400)",
        "time_cos": "cos(2 * pi * NSM / 86400)",
        "time_sin_2": "sin(4 * pi * NSM / 86400)",
        "time_cos_2": "cos(4 * pi * NSM / 86400)",
        "is_weekend_num": "if(WeekStatus == \"Weekend\", 1.0, 0.0)",
        "overtime_weekend_active": "if(WeekStatus == \"Weekend\" && Usage_kWh >= 30, 1.0, 0.0)",
        # Causal active kinematics & tap-dip metallurgical features (RapidMiner lag names: Attr-k, lead: Attr+k)
        "ramp_15m": "Usage_kWh - [Usage_kWh-1]",
        "prev_ramp_15m": "[Usage_kWh-1] - [Usage_kWh-2]",
        "accel_15m": "(Usage_kWh - [Usage_kWh-1]) - ([Usage_kWh-1] - [Usage_kWh-2])",
        "ramp_1h": "Usage_kWh - [Usage_kWh-4]",
        "ramp_2h": "Usage_kWh - [Usage_kWh-8]",
        "mean_1h": "(Usage_kWh + [Usage_kWh-1] + [Usage_kWh-2] + [Usage_kWh-3]) / 4.0",
        "recent_max_45m": "max([Usage_kWh-1], max([Usage_kWh-2], [Usage_kWh-3]))",
        "tap_dip_score": "if(Usage_kWh >= 55 && max([Usage_kWh-1], max([Usage_kWh-2], [Usage_kWh-3])) >= 90, max(0, max([Usage_kWh-1], max([Usage_kWh-2], [Usage_kWh-3])) - Usage_kWh), 0)",
        # Causal AC phasor & carbon telemetry
        "apparent_power_kva": "4.0 * sqrt(pow(Usage_kWh, 2) + pow([Lagging_Current_Reactive.Power_kVarh] - Leading_Current_Reactive_Power_kVarh, 2))",
        "reactive_ramp_15m": "[Lagging_Current_Reactive.Power_kVarh] - [Lagging_Current_Reactive.Power_kVarh-1]",
        "pf_ramp_15m": "Lagging_Current_Power_Factor - [Lagging_Current_Power_Factor-1]",
        "pf_penalty_deficit": "if(Usage_kWh > 20 && Lagging_Current_Power_Factor < 90, 90 - Lagging_Current_Power_Factor, 0)",
        "tan_phi_inductive": "[Lagging_Current_Reactive.Power_kVarh] / (Usage_kWh + 1.0)",
        "co2_intensity": "1000.0 * [CO2(tCO2)] / (Usage_kWh + 0.5)",
        # Chronological split integer YYYYMM (RapidMiner DATE_UNIT_MONTH is 0-indexed: Jan=0..Dec=11)
        "ym_code": "date_get(date, DATE_UNIT_YEAR) * 100 + date_get(date, DATE_UNIT_MONTH)",
        # Exact 3-consecutive-slot sustained peak onset within next 15-60 min (uses Lead U1..U6, then dropped!)
        "s1": f"if(Usage_kWh < {T} && [Usage_kWh+1] >= {T} && [Usage_kWh+2] >= {T} && [Usage_kWh+3] >= {T}, 1, 0)",
        "s2": f"if([Usage_kWh+1] < {T} && [Usage_kWh+2] >= {T} && [Usage_kWh+3] >= {T} && [Usage_kWh+4] >= {T}, 1, 0)",
        "s3": f"if([Usage_kWh+2] < {T} && [Usage_kWh+3] >= {T} && [Usage_kWh+4] >= {T} && [Usage_kWh+5] >= {T}, 1, 0)",
        "s4": f"if([Usage_kWh+3] < {T} && [Usage_kWh+4] >= {T} && [Usage_kWh+5] >= {T} && [Usage_kWh+6] >= {T}, 1, 0)",
        "peak_within_hour": "if(s1 + s2 + s3 + s4 > 0, \"yes\", \"no\")",
    })
    connect(graph, prev_op, prev_port, "Derive Physics Features & Label", "table input")

    # 4. Keep ONLY eligible pre-threshold rows (`Usage_kWh < 102.02`) with non-missing lag(96) & label leads
    _filter_expr(
        graph, "Filter Eligible Rows",
        f"Usage_kWh < {T} && !missing([Usage_kWh-96]) && !missing([Usage_kWh+6])",
    )
    connect(graph, "Derive Physics Features & Label", "table output", "Filter Eligible Rows", "example set input")

    # 5. Strictly drop ALL future helper columns (`Usage_kWh+1..+6`, `s1..s4`), `Load_Type`, and nominal calendar strings!
    operator(
        graph, "Select Strictly Causal Columns", "select_attributes",
        attribute_filter_type="regular_expression",
        regular_expression="^(Load_Type|WeekStatus|Day_of_week|NSM|Usage_kWh\\+[1-6]|s[1-4]|Lagging_Current_Reactive\\.Power_kVarh-1|Lagging_Current_Power_Factor-1)$",
        invert_selection="true",
        include_special_attributes="false",
    )
    connect(graph, "Filter Eligible Rows", "example set output", "Select Strictly Causal Columns", "example set input")

    # 6. Assign `peak_within_hour` -> label and `date` -> id
    r_op = operator(graph, "Set Roles", "blending:set_role")
    lst = ET.SubElement(r_op, "list", key="set_roles")
    ET.SubElement(lst, "parameter", key="peak_within_hour", value="label")
    ET.SubElement(lst, "parameter", key="date", value="id")
    connect(graph, "Select Strictly Causal Columns", "example set output", "Set Roles", "example set input")

    # 7. Split strictly chronologically into Train (Jan-Aug: ym_code <= 201807 in 0-indexed month!),
    #    Validation (Sep-Oct: 201808..201809), Test (Nov-Dec: >= 201810).
    #    Note: RapidMiner date_get(DATE_UNIT_MONTH) is 0-based (Jan=0, Aug=7, Sep=8, Oct=9, Nov=10, Dec=11)!
    operator(graph, "Multiply Clean Data", "multiply")
    connect(graph, "Set Roles", "example set output", "Multiply Clean Data", "input")

    _filter_expr(graph, "Split Train Jan-Aug", "ym_code <= 201807")
    _filter_expr(graph, "Split Val Sep-Oct", "ym_code >= 201808 && ym_code <= 201809")
    _filter_expr(graph, "Split Test Nov-Dec", "ym_code >= 201810")
    connect(graph, "Multiply Clean Data", "output 1", "Split Train Jan-Aug", "example set input")
    connect(graph, "Multiply Clean Data", "output 2", "Split Val Sep-Oct", "example set input")
    connect(graph, "Multiply Clean Data", "output 3", "Split Test Nov-Dec", "example set input")

    # Drop helper `ym_code` before training/scoring so models never see month index!
    for sp_nm, drop_nm in (
        ("Split Train Jan-Aug", "Clean Train"),
        ("Split Val Sep-Oct", "Clean Val"),
        ("Split Test Nov-Dec", "Clean Test"),
    ):
        operator(
            graph, drop_nm, "select_attributes",
            attribute_filter_type="single",
            attribute="ym_code",
            invert_selection="true",
            include_special_attributes="false",
        )
        connect(graph, sp_nm, "example set output", drop_nm, "example set input")

    operator(graph, "Mul Train", "multiply")
    operator(graph, "Mul Val", "multiply")
    operator(graph, "Mul Test", "multiply")
    connect(graph, "Clean Train", "example set output", "Mul Train", "input")
    connect(graph, "Clean Val", "example set output", "Mul Val", "input")
    connect(graph, "Clean Test", "example set output", "Mul Test", "input")

    # 8. Train Pure Native H2O GBT & Pure Native Parallel Random Forest, score Val & Test, write CSVs
    learners = [
        ("Pure GBT", "h2o:gradient_boosted_trees", {
            "number_of_trees": 150, "maximal_depth": 4, "min_rows": 35,
            "learning_rate": 0.06, "early_stopping": "false",
            "reproducible": "true", "maximum_number_of_threads": 4,
        }, "pure_rm_gbt"),
        ("Pure RF", "concurrency:parallel_random_forest", {
            "number_of_trees": 120, "maximal_depth": 10, "minimal_leaf_size": 20,
            "apply_pruning": "false", "apply_prepruning": "true",
        }, "pure_rm_rf"),
    ]
    for idx, (lname, lclass, lparams, slug) in enumerate(learners, start=1):
        operator(graph, f"{lname} Fit", lclass, **lparams)
        operator(graph, f"{lname} MulMod", "multiply")
        operator(graph, f"{lname} Apply Val", "apply_model")
        operator(graph, f"{lname} Apply Test", "apply_model")
        operator(graph, f"{lname} Write Val", "write_csv",
                 csv_file=win_path(suite_dir / f"{slug}_validation_scores.csv"),
                 column_separator=",", write_attribute_names="true")
        operator(graph, f"{lname} Write Test", "write_csv",
                 csv_file=win_path(suite_dir / f"{slug}_test_scores.csv"),
                 column_separator=",", write_attribute_names="true")

        connect(graph, "Mul Train", f"output {idx}", f"{lname} Fit", "training set")
        connect(graph, f"{lname} Fit", "model", f"{lname} MulMod", "input")
        connect(graph, f"{lname} MulMod", "output 1", f"{lname} Apply Val", "model")
        connect(graph, f"{lname} MulMod", "output 2", f"{lname} Apply Test", "model")
        connect(graph, "Mul Val", f"output {idx}", f"{lname} Apply Val", "unlabelled data")
        connect(graph, "Mul Test", f"output {idx}", f"{lname} Apply Test", "unlabelled data")
        connect(graph, f"{lname} Apply Val", "labelled data", f"{lname} Write Val", "input")
        connect(graph, f"{lname} Apply Test", "labelled data", f"{lname} Write Test", "input")
        # Show the scored Nov-Dec table and the boosted model in Studio's Results view.
        ET.SubElement(graph, "connect", from_op=f"{lname} Write Test", from_port="through", to_port=f"result {idx}")
        if "GBT" in lname:
            ET.SubElement(graph, "connect", from_op=f"{lname} MulMod", from_port="output 3", to_port="result 3")

    place(graph, LAYOUT)
    ET.indent(root, space="  ")
    out_path = suite_dir / "00_pure_rapidminer_end_to_end.rmp"
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def evaluate_pure_e2e(suite_dir: Path) -> dict:
    """Evaluate the 100% pure zero-Python RapidMiner models on locked Nov-Dec holdout."""
    from advanced_pipeline import select_tier_cutoff

    times, usage = load_readings()
    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    thresh = float(np.quantile(usage[:tr_end], 0.95, method="inverted_cdf"))
    va_rows, va_ev = build_period(times, usage, thresh, tr_end, val_end)
    te_rows, te_ev = build_period(times, usage, thresh, val_end, len(times))
    val_days = (VALIDATION_END - TRAIN_END).days
    test_days = (datetime(2019, 1, 1) - VALIDATION_END).days

    def load_score_map(path: Path) -> dict[str, float]:
        out = {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                # Parse RapidMiner date export cleanly (e.g., "Nov 1, 2018 12:00:00 AM UTC" or ISO)
                raw_d = r["date"].strip()
                dt = None
                for fmt in ("%b %d, %Y %I:%M:%S %p %Z", "%b %d, %Y, %I:%M:%S %p %Z",
                            "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M"):
                    try:
                        # Strip trailing timezone abbreviation if present
                        cleaned = raw_d.rsplit(" ", 1)[0] if fmt.endswith("%Z") else raw_d
                        fmt_clean = fmt.replace(" %Z", "")
                        dt = datetime.strptime(cleaned, fmt_clean)
                        break
                    except ValueError:
                        continue
                if dt is not None:
                    out[dt.isoformat(sep=" ")] = float(r["confidence(yes)"])
        return out

    report = {"workflow": "00_pure_rapidminer_end_to_end.rmp (Zero Python Preprocessing)", "models": {}}
    for slug, label in (("pure_rm_gbt", "Pure RapidMiner H2O GBT"), ("pure_rm_rf", "Pure RapidMiner Parallel RF")):
        va_map = load_score_map(suite_dir / f"{slug}_validation_scores.csv")
        te_map = load_score_map(suite_dir / f"{slug}_test_scores.csv")
        va_s = np.asarray([va_map.get(r["issue_time"], 0.0) for r in va_rows], dtype=float)
        te_s = np.asarray([te_map.get(r["issue_time"], 0.0) for r in te_rows], dtype=float)
        attach_scores(va_rows, slug, va_s)
        attach_scores(te_rows, slug, te_s)
        c_t1, _ = select_tier_cutoff(va_rows, va_ev, slug, val_days, 0.50)
        c_t3, _ = select_tier_cutoff(va_rows, va_ev, slug, val_days, 1.40)
        report["models"][slug] = {
            "label": label,
            "matched_val_rows": int(sum(1 for r in va_rows if r["issue_time"] in va_map)),
            "matched_test_rows": int(sum(1 for r in te_rows if r["issue_time"] in te_map)),
            "tier1_holdout": evaluate(te_rows, te_ev, slug, c_t1, test_days),
            "tier3_holdout": evaluate(te_rows, te_ev, slug, c_t3, test_days),
        }

    # Blended Pure RapidMiner Consensus (50% Pure RF + 50% Pure GBT)
    va_b = 0.5 * np.asarray([r["pure_rm_gbt"] for r in va_rows]) + 0.5 * np.asarray([r["pure_rm_rf"] for r in va_rows])
    te_b = 0.5 * np.asarray([r["pure_rm_gbt"] for r in te_rows]) + 0.5 * np.asarray([r["pure_rm_rf"] for r in te_rows])
    attach_scores(va_rows, "pure_blend", va_b)
    attach_scores(te_rows, "pure_blend", te_b)
    c1, _ = select_tier_cutoff(va_rows, va_ev, "pure_blend", val_days, 0.50)
    c2, _ = select_tier_cutoff(va_rows, va_ev, "pure_blend", val_days, 0.90)
    c3, _ = select_tier_cutoff(va_rows, va_ev, "pure_blend", val_days, 1.40)
    report["pure_rapidminer_consensus"] = {
        "tier1_holdout": evaluate(te_rows, te_ev, "pure_blend", c1, test_days),
        "tier2_holdout": evaluate(te_rows, te_ev, "pure_blend", c2, test_days),
        "tier3_holdout": evaluate(te_rows, te_ev, "pure_blend", c3, test_days),
    }
    Path("results/pure_rapidminer_e2e.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Pure Zero-Python RapidMiner E2E Holdout:", json.dumps(report["pure_rapidminer_consensus"], indent=2))
    return report


def main():
    suite_dir = Path("rapidminer/native_suite").resolve()
    raw_csv = Path("data/Steel_industry_data.csv").resolve()
    rmp_path = build_pure_e2e_rmp(suite_dir, raw_csv)
    print(f"Generated {rmp_path}")
    run_rmp_process(rmp_path, suite_dir / "stage0_pure_e2e_run.log")
    evaluate_pure_e2e(suite_dir)


if __name__ == "__main__":
    main()
