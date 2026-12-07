"""Prepare and evaluate the native RapidMiner five-class lead-time model."""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from build_rapidminer import connect, operator
from peak_warning import evaluate, load_readings
from train_peak_warning import FEATURES, attach_scores
from walk_forward import MONTHS, aggregate, fold_periods, lead_labels, test_month


DIRECTORY = Path("rapidminer/lead_time")
LABEL = "onset_at"
LEAD_WEIGHTS = {"none": 0.0, "m15": 0.35, "m30": 1.0, "m45": 1.0, "m60": 1.0}


def label_names(rows):
    return ["none" if lead == 0 else f"m{lead}" for lead in lead_labels(rows)]


def dataset_path(month, split):
    return DIRECTORY / f"month_{month:02d}_{split}.csv"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=[*FEATURES, LABEL], extrasaction="ignore")
        writer.writeheader()
        for row, label in zip(rows, label_names(rows), strict=True):
            writer.writerow({**row, LABEL: label})


def add_scoring_branch(graph, month, split):
    prefix = f"{month:02d} {split}"
    train, score = f"{prefix} train", f"{prefix} input"
    train_role, score_role = f"{prefix} train label", f"{prefix} input label"
    fit, apply, save = f"{prefix} boosted trees", f"{prefix} apply", f"{prefix} export"
    for name, partition in ((train, "train"), (score, split)):
        operator(graph, name, "read_csv", csv_file=dataset_path(month, partition).resolve(),
                 column_separators=",", use_header_row="true")
    for name in (train_role, score_role):
        operator(graph, name, "set_role", attribute_name=LABEL, target_role="label")
    operator(graph, fit, "h2o:gradient_boosted_trees", distribution="multinomial",
             number_of_trees=120, maximal_depth=4, min_rows=40, early_stopping="false",
             reproducible="true", maximum_number_of_threads=2)
    operator(graph, apply, "apply_model")
    operator(graph, save, "write_csv", csv_file=dataset_path(month, f"{split}_scores").resolve(),
             column_separator=",", write_attribute_names="true")
    connect(graph, train, "output", train_role, "example set input")
    connect(graph, score, "output", score_role, "example set input")
    connect(graph, train_role, "example set output", fit, "training set")
    connect(graph, fit, "model", apply, "model")
    connect(graph, score_role, "example set output", apply, "unlabelled data")
    connect(graph, apply, "labelled data", save, "input")


def prepare(times, usage):
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    root = ET.Element("process", version="12.2.2")
    main_operator = operator(root, "Lead-time walk-forward evaluation", "process")
    graph = ET.SubElement(main_operator, "process", expanded="true")
    for month in MONTHS:
        training, calibration, scoring, _ = fold_periods(times, usage, month)
        for split, period in (("train", training), ("calibration", calibration), ("score", scoring)):
            write_csv(dataset_path(month, split), period[0])
        for split in ("calibration", "score"):
            add_scoring_branch(graph, month, split)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(DIRECTORY / "lead_time.rmp", encoding="utf-8", xml_declaration=True)


def read_native_probabilities(month, split, rows):
    path = dataset_path(month, f"{split}_scores")
    with path.open(encoding="utf-8-sig", newline="") as source:
        checked = []
        for native, source_row, label in zip(csv.DictReader(source), rows, label_names(rows), strict=True):
            if native[LABEL] != label or any(
                not math.isclose(float(native[feature]), source_row[feature], rel_tol=1e-5, abs_tol=1e-7)
                for feature in FEATURES
            ):
                raise ValueError(f"Native score row is misaligned: {path}")
            probabilities = {
                lead: float(native.get(f"confidence({lead})", 0)) for lead in LEAD_WEIGHTS
            }
            if (not all(0 <= probability <= 1 for probability in probabilities.values())
                    or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-6)):
                raise ValueError(f"Invalid class probabilities in {path}")
            checked.append(probabilities)
        return checked


def score_distribution(probabilities):
    return sum(probabilities[lead] * weight for lead, weight in LEAD_WEIGHTS.items())


def read_native_scores(month, split, rows):
    return [score_distribution(probabilities)
            for probabilities in read_native_probabilities(month, split, rows)]


def example_warning(times, usage, folds):
    examples = []
    for month, fold in zip(MONTHS, folds, strict=True):
        _, _, scoring, _ = fold_periods(times, usage, month)
        rows, events, _, _ = scoring
        probabilities = read_native_probabilities(month, "score", rows)
        by_time = dict(zip((row["issue_time"] for row in rows), probabilities, strict=True))
        attach_scores(rows, "lead_aware", map(score_distribution, probabilities))
        trace = []
        cutoff = fold["policies"]["lead_aware"]["cutoff"]
        evaluate(rows, events, "lead_aware", cutoff, fold["days"], trace=trace)
        for alert in trace:
            if not alert["onset_time"]:
                continue
            lead = datetime.fromisoformat(alert["onset_time"]) - datetime.fromisoformat(alert["issue_time"])
            examples.append({
                **alert, "lead_minutes": round(lead.total_seconds() / 60),
                "cutoff": cutoff, "month": fold["month"],
                "peak_threshold_kwh": fold["training_peak_kwh"],
                "probabilities": by_time[alert["issue_time"]],
            })
    return max(examples, key=lambda item: (item["lead_minutes"], item["score"]), default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    times, usage = load_readings()
    if args.step == "prepare":
        prepare(times, usage)
        return
    folds = [test_month(times, usage, month, native_lead_score=read_native_scores) for month in MONTHS]
    report = {"lead_model_engine": "RapidMiner H2O", "binary_model_engine": "scikit-learn",
              "folds": folds, "totals": aggregate(folds),
              "example_warning": example_warning(times, usage, folds)}
    Path("results/native_lead_time.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
