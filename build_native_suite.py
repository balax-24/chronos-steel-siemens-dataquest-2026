"""Generate and verify a 3-stage standalone Siemens ICX RapidMiner AI Studio 2609.0.2 suite.

Stage 1 (`01_native_prep_and_audit.rmp`):
  Ingests raw `Steel_industry_data.csv` and derives AC phasor telemetry (`apparent_power_kva`,
  `reactive_active_ratio`, `pf_penalty_deficit`, `specific_co2_kg_per_kwh`) via native RapidMiner
  `blending:generate_columns` / `generate_attributes` list expressions.

Stage 2 (`02_native_multi_family_automodel.rmp`):
  Trains and scores 5 distinct native RapidMiner model families on the 64-feature causal physics
  partitions (`row_id` carried as RapidMiner `id` role):
    1. H2O Generalized Linear Model (`h2o:logistic_regression`)
    2. H2O Gradient Boosted Trees — Binary Onset (`h2o:gradient_boosted_trees`)
    3. H2O Deep Learning MLP (`h2o:deep_learning`)
    4. Parallel Random Forest (`concurrency:parallel_random_forest`)
    5. H2O Gradient Boosted Trees — 5-Class Lead-Time (`h2o:gradient_boosted_trees`, multinomial)

Stage 3 (`03_native_ensemble_scoring.rmp`):
  Joins the native H2O GBT Binary, H2O Deep Learning, and H2O 5-Class Lead-Time score tables by
  `row_id` inside RapidMiner (`concurrency:join`), computes the active-furnace regime gate and
  multi-family consensus probability, and flags ISA-18.2 Tier 1 / Tier 2 / Tier 3 operator alerts.
"""

from pathlib import Path
from xml.etree import ElementTree as ET

from build_rapidminer import connect, operator


def win_path(path: Path) -> str:
    text = str(path.resolve())
    if text.startswith("/mnt/") and len(text) > 6 and text[6] == "/":
        drive = text[5].upper()
        return f"{drive}:" + text[6:].replace("/", "\\")
    return text


def add_function_list(op_node: ET.Element, mapping: dict[str, str]) -> None:
    lst = ET.SubElement(op_node, "list", key="function_descriptions")
    for attr_name, expr in mapping.items():
        ET.SubElement(lst, "parameter", key=attr_name, value=expr)


def add_roles(op_node: ET.Element, label_col: str, id_col: str = "row_id") -> None:
    """Configure `blending:set_role` to assign both `label` and `id` roles cleanly."""
    lst = ET.SubElement(op_node, "list", key="set_roles")
    ET.SubElement(lst, "parameter", key=label_col, value="label")
    ET.SubElement(lst, "parameter", key=id_col, value="id")


def build_stage_1(suite_dir: Path, raw_csv: Path) -> Path:
    root = ET.Element("process", version="12.2.2")
    main_op = operator(root, "Stage 1 - Native Ingest and AC Phasor Telemetry Audit", "process")
    graph = ET.SubElement(main_op, "process", expanded="true")

    operator(
        graph, "Read Raw Steel CSV", "read_csv",
        csv_file=win_path(raw_csv), column_separators=",", use_header_row="true",
    )
    gen_op = operator(graph, "Derive AC Phasor & Carbon Telemetry", "blending:generate_columns")
    add_function_list(gen_op, {
        "apparent_power_kva": (
            "4.0 * sqrt(pow(Usage_kWh, 2) + "
            "pow([Lagging_Current_Reactive.Power_kVarh] - Leading_Current_Reactive_Power_kVarh, 2))"
        ),
        "reactive_active_ratio": "[Lagging_Current_Reactive.Power_kVarh] / (Usage_kWh + 1.0)",
        "pf_penalty_deficit": "if(Usage_kWh > 20 && Lagging_Current_Power_Factor < 90, 90 - Lagging_Current_Power_Factor, 0)",
        "specific_co2_kg_per_kwh": "1000.0 * [CO2(tCO2)] / (Usage_kWh + 0.5)",
    })
    operator(
        graph, "Export Audited Raw Telemetry", "write_csv",
        csv_file=win_path(suite_dir / "audited_raw_telemetry.csv"),
        column_separator=",", write_attribute_names="true",
    )

    connect(graph, "Read Raw Steel CSV", "output", "Derive AC Phasor & Carbon Telemetry", "table input")
    connect(graph, "Derive AC Phasor & Carbon Telemetry", "table output", "Export Audited Raw Telemetry", "input")

    ET.indent(root, space="  ")
    path = suite_dir / "01_native_prep_and_audit.rmp"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def add_model_branch(
    graph: ET.Element,
    prefix: str,
    inputs_dir: Path,
    suite_dir: Path,
    train_csv: str,
    score_csv: str,
    out_csv: str,
    label_col: str,
    learner: str,
    params: dict,
) -> None:
    tr_op, sc_op = f"{prefix} train", f"{prefix} input"
    tr_role, sc_role = f"{prefix} train_role", f"{prefix} input_role"
    fit_op, app_op, out_op = f"{prefix} fit", f"{prefix} apply", f"{prefix} write"

    operator(graph, tr_op, "read_csv", csv_file=win_path(inputs_dir / train_csv),
             column_separators=",", use_header_row="true")
    operator(graph, sc_op, "read_csv", csv_file=win_path(inputs_dir / score_csv),
             column_separators=",", use_header_row="true")

    r_tr = operator(graph, tr_role, "blending:set_role")
    add_roles(r_tr, label_col, "row_id")
    r_sc = operator(graph, sc_role, "blending:set_role")
    add_roles(r_sc, label_col, "row_id")

    operator(graph, fit_op, learner, **params)
    operator(graph, app_op, "apply_model")
    operator(graph, out_op, "write_csv", csv_file=win_path(suite_dir / out_csv),
             column_separator=",", write_attribute_names="true")

    connect(graph, tr_op, "output", tr_role, "example set input")
    connect(graph, sc_op, "output", sc_role, "example set input")
    connect(graph, tr_role, "example set output", fit_op, "training set")
    connect(graph, fit_op, "model", app_op, "model")
    connect(graph, sc_role, "example set output", app_op, "unlabelled data")
    connect(graph, app_op, "labelled data", out_op, "input")


def build_stage_2(suite_dir: Path, inputs_dir: Path) -> Path:
    root = ET.Element("process", version="12.2.2")
    main_op = operator(root, "Stage 2 - 64-Feature Multi-Family Native AI Studio Training", "process")
    graph = ET.SubElement(main_op, "process", expanded="true")

    families = (
        ("RM Logistic", "h2o:logistic_regression", {
            "standardize": "true", "use_regularization": "true",
        }, "binary_train.csv", "binary", "peak_within_hour"),
        ("RM GBT Binary", "h2o:gradient_boosted_trees", {
            "number_of_trees": 140, "maximal_depth": 3, "min_rows": 45,
            "learning_rate": 0.045, "early_stopping": "false",
            "reproducible": "true", "maximum_number_of_threads": 4,
        }, "binary_train.csv", "binary", "peak_within_hour"),
        ("RM Deep Learning", "h2o:deep_learning", {
            "epochs": 18, "reproducible": "true", "activation": "Rectifier",
            "standardize": "true",
        }, "binary_train.csv", "binary", "peak_within_hour"),
        ("RM Random Forest", "concurrency:parallel_random_forest", {
            "number_of_trees": 140, "maximal_depth": 10, "minimal_leaf_size": 18,
            "apply_pruning": "false", "apply_prepruning": "true",
        }, "binary_train.csv", "binary", "peak_within_hour"),
        ("RM GBT 5Class Lead", "h2o:gradient_boosted_trees", {
            "distribution": "multinomial", "number_of_trees": 140, "maximal_depth": 3,
            "min_rows": 45, "learning_rate": 0.045, "early_stopping": "false",
            "reproducible": "true", "maximum_number_of_threads": 4,
        }, "multiclass_train.csv", "multiclass", "onset_at"),
    )

    for fam_name, learner, params, tr_file, prefix_kind, lbl in families:
        slug = fam_name.lower().replace(" ", "_")
        for split in ("validation", "test"):
            add_model_branch(
                graph, f"{fam_name} {split}", inputs_dir, suite_dir,
                tr_file, f"{prefix_kind}_{split}.csv", f"{slug}_{split}_scores.csv",
                lbl, learner, params,
            )

    ET.indent(root, space="  ")
    path = suite_dir / "02_native_multi_family_automodel.rmp"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def build_stage_3(suite_dir: Path) -> Path:
    """Native RapidMiner 4-family consensus join (RF + GLM + GBT Binary + 5-Class Lead) & ISA-18.2 tiering."""
    root = ET.Element("process", version="12.2.2")
    main_op = operator(root, "Stage 3 - Native 4-Family Consensus Join & ISA-18.2 Tiering", "process")
    graph = ET.SubElement(main_op, "process", expanded="true")

    for split in ("validation", "test"):
        rf_file = suite_dir / f"rm_random_forest_{split}_scores.csv"
        lr_file = suite_dir / f"rm_logistic_{split}_scores.csv"
        gbt_file = suite_dir / f"rm_gbt_binary_{split}_scores.csv"
        mc_file = suite_dir / f"rm_gbt_5class_lead_{split}_scores.csv"

        r_rf, r_lr, r_gbt, r_mc = f"Read RF {split}", f"Read GLM {split}", f"Read GBT {split}", f"Read 5Class {split}"
        id_rf, id_lr, id_gbt, id_mc = f"ID RF {split}", f"ID GLM {split}", f"ID GBT {split}", f"ID 5Class {split}"
        gen_lr, sel_lr = f"Prep GLM {split}", f"Select GLM {split}"
        gen_gbt, sel_gbt = f"Prep GBT {split}", f"Select GBT {split}"
        gen_mc, sel_mc = f"Prep 5Class {split}", f"Select 5Class {split}"
        jn1, jn2, jn3 = f"Join RF+GLM {split}", f"Join +GBT {split}", f"Join +5Class {split}"
        op_gen = f"Native 4-Family Consensus {split}"
        op_write = f"Export Tiered Native {split}"

        operator(graph, r_rf, "read_csv", csv_file=win_path(rf_file), column_separators=",", use_header_row="true")
        operator(graph, r_lr, "read_csv", csv_file=win_path(lr_file), column_separators=",", use_header_row="true")
        operator(graph, r_gbt, "read_csv", csv_file=win_path(gbt_file), column_separators=",", use_header_row="true")
        operator(graph, r_mc, "read_csv", csv_file=win_path(mc_file), column_separators=",", use_header_row="true")

        for op_nm in (id_rf, id_lr, id_gbt, id_mc):
            operator(graph, op_nm, "set_role", attribute_name="row_id", target_role="id")

        g_lr = operator(graph, gen_lr, "blending:generate_columns")
        add_function_list(g_lr, {"glm_prob_yes": "[confidence(yes)]"})
        operator(graph, sel_lr, "blending:select_attributes",
                 type="include attributes", attribute_filter_type="a subset",
                 select_subset="glm_prob_yes", include_special_attributes="false")

        g_gbt = operator(graph, gen_gbt, "blending:generate_columns")
        add_function_list(g_gbt, {"gbt_prob_yes": "[confidence(yes)]"})
        operator(graph, sel_gbt, "blending:select_attributes",
                 type="include attributes", attribute_filter_type="a subset",
                 select_subset="gbt_prob_yes", include_special_attributes="false")

        g_mc = operator(graph, gen_mc, "blending:generate_columns")
        add_function_list(g_mc, {
            "lead_weighted_prob": (
                "0.78 * [confidence(m15)] + 1.0 * [confidence(m30)] + "
                "1.0 * [confidence(m45)] + 1.0 * [confidence(m60)]"
            ),
        })
        operator(graph, sel_mc, "blending:select_attributes",
                 type="include attributes", attribute_filter_type="a subset",
                 select_subset="lead_weighted_prob", include_special_attributes="false")

        operator(graph, jn1, "concurrency:join", join_type="inner", use_id_attribute_as_key="true")
        operator(graph, jn2, "concurrency:join", join_type="inner", use_id_attribute_as_key="true")
        operator(graph, jn3, "concurrency:join", join_type="inner", use_id_attribute_as_key="true")

        g_cons = operator(graph, op_gen, "blending:generate_columns")
        add_function_list(g_cons, {
            "active_plant_gate": "if((max_24h_kwh < 45 && precursor_electrical_activity < 0.5) || (max_24h_kwh < 25 && latest_kwh < 25), 0.01, 1.0)",
            "native_consensus_score": (
                "active_plant_gate * (0.38 * [confidence(yes)] + 0.24 * glm_prob_yes + 0.20 * lead_weighted_prob + 0.18 * gbt_prob_yes)"
            ),
            "native_isa_tier": (
                "if(native_consensus_score >= 0.20, \"tier1_actionable\", "
                "if(native_consensus_score >= 0.13, \"tier2_balanced\", "
                "if(native_consensus_score >= 0.08, \"tier3_early_watch\", \"normal\")))"
            ),
        })
        operator(graph, op_write, "write_csv", csv_file=win_path(suite_dir / f"native_tiered_{split}.csv"),
                 column_separator=",", write_attribute_names="true")

        connect(graph, r_rf, "output", id_rf, "example set input")
        connect(graph, r_lr, "output", id_lr, "example set input")
        connect(graph, r_gbt, "output", id_gbt, "example set input")
        connect(graph, r_mc, "output", id_mc, "example set input")

        connect(graph, id_lr, "example set output", gen_lr, "table input")
        connect(graph, gen_lr, "table output", sel_lr, "example set input")

        connect(graph, id_gbt, "example set output", gen_gbt, "table input")
        connect(graph, gen_gbt, "table output", sel_gbt, "example set input")

        connect(graph, id_mc, "example set output", gen_mc, "table input")
        connect(graph, gen_mc, "table output", sel_mc, "example set input")

        connect(graph, id_rf, "example set output", jn1, "left")
        connect(graph, sel_lr, "example set output", jn1, "right")
        connect(graph, jn1, "join", jn2, "left")
        connect(graph, sel_gbt, "example set output", jn2, "right")
        connect(graph, jn2, "join", jn3, "left")
        connect(graph, sel_mc, "example set output", jn3, "right")
        connect(graph, jn3, "join", op_gen, "table input")
        connect(graph, op_gen, "table output", op_write, "input")

    ET.indent(root, space="  ")
    path = suite_dir / "03_native_ensemble_scoring.rmp"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def main() -> None:
    suite_dir = Path("rapidminer/native_suite").resolve()
    suite_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = Path("rapidminer/advanced_inputs").resolve()
    raw_csv = Path("data/Steel_industry_data.csv").resolve()

    p1 = build_stage_1(suite_dir, raw_csv)
    p2 = build_stage_2(suite_dir, inputs_dir)
    p3 = build_stage_3(suite_dir)
    print("Generated 3-stage RapidMiner suite:")
    for p in (p1, p2, p3):
        print(" ", p)


if __name__ == "__main__":
    main()
