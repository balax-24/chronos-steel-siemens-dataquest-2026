"""CHRONOS-STEEL v6: Stage 6 native RapidMiner workflow (06_v6_blocked_validation.rmp).

Three native learners (parallel random forest, H2O gradient boosting, H2O logistic regression) are validated on Jan-Aug
with 5-fold cross-validation using LINEAR (contiguous, unshuffled) sampling, then refitted and scored on Sep-Oct and
Nov-Dec. Shuffled folds put neighbouring 15-minute rows on both sides of the split and can inflate the result; the same
validation is therefore run a second time with shuffling, so the size of that effect is visible.
"""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from build_native_suite import add_roles, win_path
from build_rapidminer import connect, operator, place
from run_native_rapidminer_64 import run_rmp_process

SUITE = Path("rapidminer/native_suite")
INPUTS = Path("rapidminer/advanced_inputs")
PERF = dict(main_criterion="AUC", AUC="true", precision="false", recall="false", accuracy="false")
LEARNERS = {
    "RF": ("concurrency:parallel_random_forest", dict(
        number_of_trees=100, maximal_depth=12, apply_pruning="false", apply_prepruning="true", minimal_leaf_size=14,
        use_local_random_seed="true", local_random_seed=42)),
    "GBT": ("h2o:gradient_boosted_trees", dict(
        number_of_trees=100, maximal_depth=4, min_rows=40, learning_rate=0.05, early_stopping="false",
        reproducible="true", maximum_number_of_threads=4)),
    "GLM": ("h2o:logistic_regression", {}),
}


def add_validation(graph, name, learner, source, port, sampling, out_csv):
    cv = operator(graph, name, "concurrency:cross_validation", number_of_folds=5, sampling_type=sampling,
                  split_on_batch_attribute="false", leave_one_out="false", use_local_random_seed="true",
                  local_random_seed=42, enable_parallel_execution="false")
    fit = ET.SubElement(cv, "process", expanded="true")
    operator(fit, f"{name} Model", LEARNERS[learner][0], **LEARNERS[learner][1])
    ET.SubElement(fit, "connect", from_port="training set", to_op=f"{name} Model", to_port="training set")
    ET.SubElement(fit, "connect", from_op=f"{name} Model", from_port="model", to_port="model")
    test = ET.SubElement(cv, "process", expanded="true")
    operator(test, f"{name} Apply", "apply_model")
    operator(test, f"{name} AUC", "performance_binominal_classification", **PERF)
    ET.SubElement(test, "connect", from_port="model", to_op=f"{name} Apply", to_port="model")
    ET.SubElement(test, "connect", from_port="test set", to_op=f"{name} Apply", to_port="unlabelled data")
    connect(test, f"{name} Apply", "labelled data", f"{name} AUC", "labelled data")
    ET.SubElement(test, "connect", from_op=f"{name} AUC", from_port="performance", to_port="performance 1")
    connect(graph, source, port, name, "example set")
    add_perf_export(graph, name, "performance 1", out_csv)


def add_perf_export(graph, source, port, out_csv):
    operator(graph, f"{source} to Data", "performance_to_data")
    operator(graph, f"Write {source}", "write_csv", csv_file=win_path(SUITE / out_csv), column_separator=",",
             write_attribute_names="true")
    connect(graph, source, port, f"{source} to Data", "performance vector")
    connect(graph, f"{source} to Data", "example set", f"Write {source}", "input")


def build():
    root = ET.Element("process", version="12.2.2")
    main_op = operator(root, "Stage 6 - Blocked against shuffled validation, three native learners", "process")
    graph = ET.SubElement(main_op, "process", expanded="true")
    for split, file in (("Train", "binary_train"), ("Validation", "binary_validation"), ("Test", "binary_test")):
        operator(graph, f"Read {split}", "read_csv", csv_file=win_path(INPUTS / f"{file}.csv"), column_separators=",",
                 use_header_row="true")
        add_roles(operator(graph, f"Role {split}", "blending:set_role"), "peak_within_hour", "row_id")
        connect(graph, f"Read {split}", "output", f"Role {split}", "example set input")
    operator(graph, "Copy Train", "multiply")
    connect(graph, "Role Train", "example set output", "Copy Train", "input")
    for split in ("Validation", "Test"):
        operator(graph, f"Copy {split}", "multiply")
        connect(graph, f"Role {split}", "example set output", f"Copy {split}", "input")
    for k, (learner, (op, params)) in enumerate(LEARNERS.items()):
        low = learner.lower()
        add_validation(graph, f"{learner} Blocked CV", learner, "Copy Train", f"output {3 * k + 1}", "linear sampling",
                       f"rm_v6_{low}_cv_blocked.csv")
        add_validation(graph, f"{learner} Shuffled CV", learner, "Copy Train", f"output {3 * k + 2}",
                       "shuffled sampling", f"rm_v6_{low}_cv_shuffled.csv")
        operator(graph, f"{learner} Final", op, **params)
        connect(graph, "Copy Train", f"output {3 * k + 3}", f"{learner} Final", "training set")
        operator(graph, f"Copy {learner} Model", "multiply")
        connect(graph, f"{learner} Final", "model", f"Copy {learner} Model", "input")
        for j, split in enumerate(("Validation", "Test"), start=1):
            tag = f"{learner} {split}"
            operator(graph, f"Apply {tag}", "apply_model")
            operator(graph, f"AUC {tag}", "performance_binominal_classification", **PERF)
            operator(graph, f"Write {tag} Scores", "write_csv", column_separator=",", write_attribute_names="true",
                     csv_file=win_path(SUITE / f"rm_v6_{low}_{split.lower()}_scores.csv"))
            connect(graph, f"Copy {learner} Model", f"output {j}", f"Apply {tag}", "model")
            connect(graph, f"Copy {split}", f"output {k + 1}", f"Apply {tag}", "unlabelled data")
            connect(graph, f"Apply {tag}", "labelled data", f"AUC {tag}", "labelled data")
            connect(graph, f"AUC {tag}", "example set", f"Write {tag} Scores", "input")
            add_perf_export(graph, f"AUC {tag}", "performance", f"rm_v6_{low}_auc_{split.lower()}.csv")
        # Show the blocked CV and Nov-Dec performance (AUC and ROC curve) in Studio's Results view.
        for j, shown in enumerate((f"{learner} Blocked CV", f"AUC {learner} Test")):
            ET.SubElement(graph, "connect", from_op=f"{shown} to Data", from_port="performance vector", to_port=f"result {2 * k + j + 1}")
    rows = [[None] * 3 for _ in range(12)]
    for r, split in ((0, "Train"), (2, "Validation"), (3, "Test")):
        rows[r] = [f"Read {split}", f"Role {split}", f"Copy {split}"]
    for k, m in enumerate(LEARNERS):
        for r, kind in enumerate(("Blocked CV", "Shuffled CV")):
            rows[4 * k + r] += [f"{m} {kind}", f"{m} {kind} to Data", f"Write {m} {kind}"]
        for r, split in enumerate(("Validation", "Test")):
            t = f"{m} {split}"
            rows[4 * k + 2 + r] += ([f"{m} Final", f"Copy {m} Model"] if r == 0 else [None, None]) + [
                f"Apply {t}", f"AUC {t}", f"AUC {t} to Data", f"Write AUC {t}", f"Write {t} Scores"]
    place(graph, rows, dy=150)
    ET.indent(root, space="  ")
    path = SUITE / "06_v6_blocked_validation.rmp"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def read_auc(name):
    with (SUITE / name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["Criterion"].strip().upper() == "AUC":
                sd = row["Standard Deviation"].strip()
                return {"auc": float(row["Value"]), "sd": float(sd) if sd else None}  # one test set has no spread
    raise ValueError(f"no AUC in {name}")


def main():
    path = build()
    run_rmp_process(path, SUITE / "stage6_v6_run.log")
    parts = (("blocked_cv", "cv_blocked"), ("shuffled_cv", "cv_shuffled"), ("sep_oct", "auc_validation"), ("nov_dec", "auc_test"))
    out = {"workflow": path.as_posix(), "features": 72,
           "models": {m: {k: read_auc(f"rm_v6_{m.lower()}_{v}.csv") for k, v in parts} for m in LEARNERS}}
    Path("results/rapidminer_v6.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
