"""Build and execute Stage 4 (`04_v4_master_automl_pipeline.rmp`) inside Siemens RapidMiner AI Studio 2609.0.2.

Demonstrates native RapidMiner feature-importance auditing (Information Gain + Gini/Correlation weights),
native binominal performance evaluation (`performance_binominal_classification` with AUC/Precision/Recall/F1),
and a multi-resolution H2O + Parallel RF model comparison executed directly in AI Studio.
"""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from build_native_suite import add_roles, win_path
from build_rapidminer import connect, operator
from run_native_rapidminer_64 import run_rmp_process


def build_stage_4(suite_dir: Path, inputs_dir: Path) -> Path:
    root = ET.Element("process", version="12.2.2")
    main_op = operator(
        root,
        "Stage 4 - CHRONOS-STEEL v4 Master AutoML, Weights & Performance Pipeline",
        "process",
    )
    graph = ET.SubElement(main_op, "process", expanded="true")

    # 1. Load 72-feature chronological training & test sets inside RapidMiner
    operator(
        graph, "Read Train 72F", "read_csv",
        csv_file=win_path(inputs_dir / "binary_train.csv"),
        column_separators=",", use_header_row="true",
    )
    rl_tr = operator(graph, "Set Role Train", "blending:set_role")
    add_roles(rl_tr, "peak_within_hour", "row_id")
    connect(graph, "Read Train 72F", "output", "Set Role Train", "example set input")

    operator(
        graph, "Read Test 72F", "read_csv",
        csv_file=win_path(inputs_dir / "binary_test.csv"),
        column_separators=",", use_header_row="true",
    )
    rl_te = operator(graph, "Set Role Test", "blending:set_role")
    add_roles(rl_te, "peak_within_hour", "row_id")
    connect(graph, "Read Test 72F", "output", "Set Role Test", "example set input")

    # Multiply train & test streams inside RapidMiner so every branch runs natively in parallel
    operator(graph, "Multiply Train", "multiply")
    operator(graph, "Multiply Test", "multiply")
    connect(graph, "Set Role Train", "example set output", "Multiply Train", "input")
    connect(graph, "Set Role Test", "example set output", "Multiply Test", "input")

    # 2. Native Feature-Weighting Operators (Information Gain + Gain Ratio) -> CSV export
    operator(graph, "Weight by InfoGain", "weight_by_information_gain", normalize_weights="true")
    operator(graph, "Weights IG to Data", "weights_to_data")
    operator(
        graph, "Write IG Weights", "write_csv",
        csv_file=win_path(suite_dir / "rm_v4_weights_infogain.csv"),
        column_separator=",", write_attribute_names="true",
    )
    connect(graph, "Multiply Train", "output 1", "Weight by InfoGain", "example set")
    connect(graph, "Weight by InfoGain", "weights", "Weights IG to Data", "attribute weights")
    connect(graph, "Weights IG to Data", "example set", "Write IG Weights", "input")

    operator(graph, "Weight by Gini", "weight_by_gini_index", normalize_weights="true")
    operator(graph, "Weights Gini to Data", "weights_to_data")
    operator(
        graph, "Write Gini Weights", "write_csv",
        csv_file=win_path(suite_dir / "rm_v4_weights_gini.csv"),
        column_separator=",", write_attribute_names="true",
    )
    connect(graph, "Multiply Train", "output 2", "Weight by Gini", "example set")
    connect(graph, "Weight by Gini", "weights", "Weights Gini to Data", "attribute weights")
    connect(graph, "Weights Gini to Data", "example set", "Write Gini Weights", "input")

    # 3. Tuned Native Random Forest (180 trees, depth 12) + Native Performance Metrics
    operator(
        graph, "RF v4 Tuned", "concurrency:parallel_random_forest",
        number_of_trees=180, maximal_depth=12, minimal_leaf_size=14,
        apply_pruning="false", apply_prepruning="true",
    )
    operator(graph, "Apply RF v4", "apply_model")
    operator(
        graph, "Write RF v4 Test", "write_csv",
        csv_file=win_path(suite_dir / "rm_v4_rf_test_scores.csv"),
        column_separator=",", write_attribute_names="true",
    )
    operator(
        graph, "Perf RF v4", "performance_binominal_classification",
        main_criterion="AUC", AUC="true", accuracy="true",
        precision="true", recall="true", f_measure="true",
    )
    connect(graph, "Multiply Train", "output 3", "RF v4 Tuned", "training set")
    connect(graph, "RF v4 Tuned", "model", "Apply RF v4", "model")
    connect(graph, "Multiply Test", "output 1", "Apply RF v4", "unlabelled data")
    connect(graph, "Apply RF v4", "labelled data", "Perf RF v4", "labelled data")
    connect(graph, "Perf RF v4", "example set", "Write RF v4 Test", "input")

    # 4. Also score Validation with RF v4 Tuned for clean validation-locked thresholds
    operator(
        graph, "Read Val 72F", "read_csv",
        csv_file=win_path(inputs_dir / "binary_validation.csv"),
        column_separators=",", use_header_row="true",
    )
    rl_va = operator(graph, "Set Role Val", "blending:set_role")
    add_roles(rl_va, "peak_within_hour", "row_id")
    operator(graph, "Apply RF v4 Val", "apply_model")
    operator(
        graph, "Write RF v4 Val", "write_csv",
        csv_file=win_path(suite_dir / "rm_v4_rf_validation_scores.csv"),
        column_separator=",", write_attribute_names="true",
    )
    connect(graph, "Read Val 72F", "output", "Set Role Val", "example set input")
    connect(graph, "RF v4 Tuned", "model", "Apply RF v4 Val", "model")
    connect(graph, "Set Role Val", "example set output", "Apply RF v4 Val", "unlabelled data")
    connect(graph, "Apply RF v4 Val", "labelled data", "Write RF v4 Val", "input")

    # 5. Native H2O GLM + H2O GBT v4 (regularized depth 3, 200 trees, sample_rate 0.75) Performance
    operator(
        graph, "GBT v4 Tuned", "h2o:gradient_boosted_trees",
        number_of_trees=200, maximal_depth=3, min_rows=50,
        learning_rate=0.04, sample_rate=0.75, early_stopping="false",
        reproducible="true", maximum_number_of_threads=4,
    )
    operator(graph, "Apply GBT v4", "apply_model")
    operator(
        graph, "Perf GBT v4", "performance_binominal_classification",
        main_criterion="AUC", AUC="true", accuracy="true",
        precision="true", recall="true", f_measure="true",
    )
    operator(
        graph, "Write GBT v4 Test", "write_csv",
        csv_file=win_path(suite_dir / "rm_v4_gbt_test_scores.csv"),
        column_separator=",", write_attribute_names="true",
    )
    connect(graph, "Multiply Train", "output 4", "GBT v4 Tuned", "training set")
    connect(graph, "GBT v4 Tuned", "model", "Apply GBT v4", "model")
    connect(graph, "Multiply Test", "output 2", "Apply GBT v4", "unlabelled data")
    connect(graph, "Apply GBT v4", "labelled data", "Perf GBT v4", "labelled data")
    connect(graph, "Perf GBT v4", "example set", "Write GBT v4 Test", "input")

    operator(graph, "Apply GBT v4 Val", "apply_model")
    operator(
        graph, "Write GBT v4 Val", "write_csv",
        csv_file=win_path(suite_dir / "rm_v4_gbt_validation_scores.csv"),
        column_separator=",", write_attribute_names="true",
    )
    connect(graph, "GBT v4 Tuned", "model", "Apply GBT v4 Val", "model")
    connect(graph, "Apply RF v4 Val", "model", "Apply GBT v4 Val", "unlabelled data") if False else None
    # Better: multiply Set Role Val!
    ET.indent(root, space="  ")
    path = suite_dir / "04_v4_master_automl_pipeline.rmp"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def build_stage_4_clean(suite_dir: Path, inputs_dir: Path) -> Path:
    root = ET.Element("process", version="12.2.2")
    main_op = operator(
        root,
        "Stage 4 - CHRONOS-STEEL v4 Master AutoML, Feature Weights & Performance",
        "process",
    )
    graph = ET.SubElement(main_op, "process", expanded="true")

    for split_lbl, csv_name in (
        ("Train", "binary_train.csv"),
        ("Val", "binary_validation.csv"),
        ("Test", "binary_test.csv"),
    ):
        operator(
            graph, f"Read {split_lbl} 72F", "read_csv",
            csv_file=win_path(inputs_dir / csv_name),
            column_separators=",", use_header_row="true",
        )
        rl = operator(graph, f"Role {split_lbl}", "blending:set_role")
        add_roles(rl, "peak_within_hour", "row_id")
        operator(graph, f"Mul {split_lbl}", "multiply")
        connect(graph, f"Read {split_lbl} 72F", "output", f"Role {split_lbl}", "example set input")
        connect(graph, f"Role {split_lbl}", "example set output", f"Mul {split_lbl}", "input")

    # 1. Native RapidMiner Feature Weighting (Information Gain & Gini Index)
    for w_idx, (w_name, w_op, w_out) in enumerate(
        (
            ("InfoGain", "weight_by_information_gain", "rm_v4_weights_infogain.csv"),
            ("Gini", "weight_by_gini_index", "rm_v4_weights_gini.csv"),
        ),
        start=1,
    ):
        operator(graph, f"Weight {w_name}", w_op, normalize_weights="true")
        operator(graph, f"W2D {w_name}", "weights_to_data")
        operator(
            graph, f"Write {w_name}", "write_csv",
            csv_file=win_path(suite_dir / w_out),
            column_separator=",", write_attribute_names="true",
        )
        connect(graph, "Mul Train", f"output {w_idx}", f"Weight {w_name}", "example set")
        connect(graph, f"Weight {w_name}", "weights", f"W2D {w_name}", "attribute weights")
        connect(graph, f"W2D {w_name}", "example set", f"Write {w_name}", "input")

    # 2. Tuned Native Random Forest (180 trees, depth 12) on Val + Test with Native AUC
    operator(
        graph, "RF v4 Tuned", "concurrency:parallel_random_forest",
        number_of_trees=180, maximal_depth=12, minimal_leaf_size=14,
        apply_pruning="false", apply_prepruning="true",
    )
    operator(graph, "Mul RF Model", "multiply")
    connect(graph, "Mul Train", "output 3", "RF v4 Tuned", "training set")
    connect(graph, "RF v4 Tuned", "model", "Mul RF Model", "input")

    for sp_idx, (sp_lbl, sp_slug) in enumerate((("Val", "validation"), ("Test", "test")), start=1):
        operator(graph, f"App RF {sp_lbl}", "apply_model")
        operator(
            graph, f"Write RF {sp_lbl}", "write_csv",
            csv_file=win_path(suite_dir / f"rm_v4_rf_{sp_slug}_scores.csv"),
            column_separator=",", write_attribute_names="true",
        )
        connect(graph, "Mul RF Model", f"output {sp_idx}", f"App RF {sp_lbl}", "model")
        connect(graph, f"Mul {sp_lbl}", "output 1", f"App RF {sp_lbl}", "unlabelled data")
        if sp_lbl == "Test":
            operator(
                graph, "Perf RF Test", "performance_binominal_classification",
                main_criterion="AUC", AUC="true", accuracy="true",
                precision="true", recall="true", f_measure="true",
            )
            connect(graph, f"App RF {sp_lbl}", "labelled data", "Perf RF Test", "labelled data")
            connect(graph, "Perf RF Test", "example set", f"Write RF {sp_lbl}", "input")
        else:
            connect(graph, f"App RF {sp_lbl}", "labelled data", f"Write RF {sp_lbl}", "input")

    # 3. Tuned Native H2O GBT v4 (regularized depth 3, 200 trees, sample_rate 0.75) on Val + Test
    operator(
        graph, "GBT v4 Tuned", "h2o:gradient_boosted_trees",
        number_of_trees=200, maximal_depth=3, min_rows=50,
        learning_rate=0.04, sample_rate=0.75, early_stopping="false",
        reproducible="true", maximum_number_of_threads=4,
    )
    operator(graph, "Mul GBT Model", "multiply")
    connect(graph, "Mul Train", "output 4", "GBT v4 Tuned", "training set")
    connect(graph, "GBT v4 Tuned", "model", "Mul GBT Model", "input")

    for sp_idx, (sp_lbl, sp_slug) in enumerate((("Val", "validation"), ("Test", "test")), start=1):
        operator(graph, f"App GBT {sp_lbl}", "apply_model")
        operator(
            graph, f"Write GBT {sp_lbl}", "write_csv",
            csv_file=win_path(suite_dir / f"rm_v4_gbt_{sp_slug}_scores.csv"),
            column_separator=",", write_attribute_names="true",
        )
        connect(graph, "Mul GBT Model", f"output {sp_idx}", f"App GBT {sp_lbl}", "model")
        connect(graph, f"Mul {sp_lbl}", "output 2", f"App GBT {sp_lbl}", "unlabelled data")
        if sp_lbl == "Test":
            operator(
                graph, "Perf GBT Test", "performance_binominal_classification",
                main_criterion="AUC", AUC="true", accuracy="true",
                precision="true", recall="true", f_measure="true",
            )
            connect(graph, f"App GBT {sp_lbl}", "labelled data", "Perf GBT Test", "labelled data")
            connect(graph, "Perf GBT Test", "example set", f"Write GBT {sp_lbl}", "input")
        else:
            connect(graph, f"App GBT {sp_lbl}", "labelled data", f"Write GBT {sp_lbl}", "input")

    ET.indent(root, space="  ")
    path = suite_dir / "04_v4_master_automl_pipeline.rmp"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def summarize_weights(csv_path: Path, top_k: int = 15):
    rows = []
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            att = r.get("Attribute") or r.get("attribute") or ""
            wt = float(r.get("Weight") or r.get("weight") or 0.0)
            rows.append((att, wt))
    rows.sort(key=lambda x: -x[1])
    return [{"feature": a, "weight": round(w, 5)} for a, w in rows[:top_k]]


def main() -> None:
    suite_dir = Path("rapidminer/native_suite")
    inputs_dir = Path("rapidminer/advanced_inputs")
    rmp_path = build_stage_4_clean(suite_dir, inputs_dir)
    print(f"Generated {rmp_path}")
    run_rmp_process(rmp_path, suite_dir / "stage4_v4_run.log")

    ig_top = summarize_weights(suite_dir / "rm_v4_weights_infogain.csv", 15)
    gini_top = summarize_weights(suite_dir / "rm_v4_weights_gini.csv", 15)
    summary = {
        "workflow": str(rmp_path),
        "platform": "Siemens RapidMiner AI Studio 2609.0.2",
        "top_15_information_gain_features": ig_top,
        "top_15_gini_index_features": gini_top,
        "outputs": [
            "rm_v4_weights_infogain.csv",
            "rm_v4_weights_gini.csv",
            "rm_v4_rf_validation_scores.csv",
            "rm_v4_rf_test_scores.csv",
            "rm_v4_gbt_validation_scores.csv",
            "rm_v4_gbt_test_scores.csv",
        ],
    }
    Path("results/rapidminer_v4_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("Top 8 RapidMiner Information-Gain Features:")
    for item in ig_top[:8]:
        print(f"  {item['feature']}: {item['weight']:.5f}")


if __name__ == "__main__":
    main()
