"""Build and execute Stage 5 (`05_v5_unsupervised_regime_anomaly.rmp`) — our 10th native
Siemens RapidMiner AI Studio 2609.0.2 workflow!

Performs completely unsupervised metallurgical regime discovery & electrical anomaly detection:
  1. `read_csv` (audited_raw_telemetry.csv — 35,040 rows)
  2. `select_attributes` (active kWh, Q_lag, Q_lead, PF_lag, apparent_power_kva, specific_co2_kg_per_kwh)
  3. `normalize` (Z-transformation)
  4. `multiply` into two parallel native pipelines:
       - Branch A: `k_means` (k=5 metallurgical regimes) -> exports `rm_v5_kmeans_clustered.csv`
       - Branch B: `detect_outlier_distances` (distance-based electrical anomaly flagging) -> exports `rm_v5_anomalies.csv`
"""

import csv
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from build_native_suite import win_path
from build_rapidminer import connect, operator
from run_native_rapidminer_64 import run_rmp_process


def build_stage_5(suite_dir: Path) -> Path:
    root = ET.Element("process", version="12.2.2")
    main_op = operator(
        root,
        "Stage 5 - Unsupervised Metallurgical Regime Clustering & Anomaly Detection",
        "process",
    )
    graph = ET.SubElement(main_op, "process", expanded="true")

    operator(
        graph, "Read Audited Telemetry", "read_csv",
        csv_file=win_path(suite_dir / "audited_raw_telemetry.csv"),
        column_separators=",", use_header_row="true",
    )
    operator(
        graph, "Select Electrical Features", "select_attributes",
        attribute_filter_type="subset",
        attributes="Usage_kWh|Lagging_Current_Reactive.Power_kVarh|Leading_Current_Reactive_Power_kVarh|Lagging_Current_Power_Factor|apparent_power_kva|specific_co2_kg_per_kwh",
    )
    operator(
        graph, "Z-Score Normalize", "normalize",
        method="Z-transformation",
    )
    operator(graph, "Multiply Stream", "multiply")

    # Branch A: K-Means k=5 Metallurgical Regime Discovery
    operator(
        graph, "K-Means 5 Regimes", "k_means",
        k=5, max_runs=10, max_optimization_steps=100, add_cluster_attribute="true",
    )
    operator(
        graph, "Write Clustered Regimes", "write_csv",
        csv_file=win_path(suite_dir / "rm_v5_kmeans_clustered.csv"),
        column_separator=",", write_attribute_names="true",
    )

    # Branch B: Distance-Based Anomaly Detection on representative stratified sample (2,000 rows -> fast!)
    operator(
        graph, "Sample Anomaly Window", "sample",
        sample="absolute", sample_size=2000, use_local_random_seed="true", local_random_seed=42,
    )
    operator(
        graph, "Detect Electrical Anomalies", "detect_outlier_distances",
        number_of_neighbors=8, number_of_outliers=80, distance_function="euclidian distance",
    )
    operator(
        graph, "Write Anomalies", "write_csv",
        csv_file=win_path(suite_dir / "rm_v5_anomalies.csv"),
        column_separator=",", write_attribute_names="true",
    )

    connect(graph, "Read Audited Telemetry", "output", "Select Electrical Features", "example set input")
    connect(graph, "Select Electrical Features", "example set output", "Z-Score Normalize", "example set input")
    connect(graph, "Z-Score Normalize", "example set output", "Multiply Stream", "input")
    connect(graph, "Multiply Stream", "output 1", "K-Means 5 Regimes", "example set")
    connect(graph, "K-Means 5 Regimes", "clustered set", "Write Clustered Regimes", "input")
    connect(graph, "Multiply Stream", "output 2", "Sample Anomaly Window", "example set input")
    connect(graph, "Sample Anomaly Window", "example set output", "Detect Electrical Anomalies", "example set input")
    connect(graph, "Detect Electrical Anomalies", "example set output", "Write Anomalies", "input")

    ET.indent(root, space="  ")
    path = suite_dir / "05_v5_unsupervised_regime_anomaly.rmp"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def main() -> None:
    suite_dir = Path("rapidminer/native_suite")
    rmp_path = build_stage_5(suite_dir)
    print(f"Generated {rmp_path}")
    run_rmp_process(rmp_path, suite_dir / "stage5_v5_run.log")

    # Summarize native RapidMiner K-Means cluster distribution & anomaly count
    cluster_counts = Counter()
    with (suite_dir / "rm_v5_kmeans_clustered.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            cluster_counts[r.get("cluster", "unknown")] += 1

    outlier_counts = Counter()
    with (suite_dir / "rm_v5_anomalies.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            outlier_counts[r.get("outlier", "unknown")] += 1

    summary = {
        "workflow": str(rmp_path),
        "platform": "Siemens RapidMiner AI Studio 2609.0.2",
        "total_rows": sum(cluster_counts.values()),
        "kmeans_k": 5,
        "cluster_counts": dict(sorted(cluster_counts.items())),
        "anomaly_counts": dict(sorted(outlier_counts.items())),
    }
    Path("results/rapidminer_v5_unsupervised.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
