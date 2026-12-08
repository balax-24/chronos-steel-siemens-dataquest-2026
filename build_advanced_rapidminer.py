"""Generate an upgraded Siemens ICX AI Studio process for the 64-feature multi-task workflow."""

from pathlib import Path
from xml.etree import ElementTree as ET

from build_rapidminer import connect, operator


def win_path(path: Path) -> str:
    text = str(path.resolve())
    if text.startswith("/mnt/") and len(text) > 6 and text[6] == "/":
        drive = text[5].upper()
        return f"{drive}:" + text[6:].replace("/", "\\")
    return text


def add_roles(op_node: ET.Element, label_col: str, id_col: str = "row_id") -> None:
    lst = ET.SubElement(op_node, "list", key="set_roles")
    ET.SubElement(lst, "parameter", key=label_col, value="label")
    ET.SubElement(lst, "parameter", key=id_col, value="id")


def add_branch(graph, prefix, subdir, train_file, score_file, out_file, label_col, learner, params):
    train, score = f"{prefix} train", f"{prefix} score_in"
    train_role, score_role = f"{prefix} train_role", f"{prefix} score_role"
    fit, apply, save = f"{prefix} learner", f"{prefix} apply", f"{prefix} export"
    directory = Path("rapidminer").resolve()
    for name, filename in ((train, train_file), (score, score_file)):
        operator(graph, name, "read_csv", csv_file=win_path(directory / subdir / filename),
                 column_separators=",", use_header_row="true")
    for name in (train_role, score_role):
        r_op = operator(graph, name, "blending:set_role")
        add_roles(r_op, label_col, "row_id")
    operator(graph, fit, learner, **params)
    operator(graph, apply, "apply_model")
    operator(graph, save, "write_csv", csv_file=win_path(directory / subdir / out_file),
             column_separator=",", write_attribute_names="true")
    connect(graph, train, "output", train_role, "example set input")
    connect(graph, score, "output", score_role, "example set input")
    connect(graph, train_role, "example set output", fit, "training set")
    connect(graph, fit, "model", apply, "model")
    connect(graph, score_role, "example set output", apply, "unlabelled data")
    connect(graph, apply, "labelled data", save, "input")


def main():
    root = ET.Element("process", version="12.2.2")
    main_operator = operator(root, "Advanced 64-feature multi-task peak warning", "process")
    graph = ET.SubElement(main_operator, "process", expanded="true")

    gbt_bin_params = {
        "number_of_trees": 160, "maximal_depth": 4, "min_rows": 35,
        "learning_rate": 0.06, "early_stopping": "false",
        "reproducible": "true", "maximum_number_of_threads": 4,
    }
    gbt_mc_params = {
        "distribution": "multinomial", "number_of_trees": 160, "maximal_depth": 4,
        "min_rows": 35, "learning_rate": 0.06, "early_stopping": "false",
        "reproducible": "true", "maximum_number_of_threads": 4,
    }

    for split in ("validation", "test"):
        add_branch(graph, f"Adv Logistic {split}", "advanced_inputs",
                   "binary_train.csv", f"binary_{split}.csv", f"adv_logistic_{split}_scores.csv",
                   "peak_within_hour", "h2o:logistic_regression", {"standardize": "true"})
        add_branch(graph, f"Adv Boosted Binary {split}", "advanced_inputs",
                   "binary_train.csv", f"binary_{split}.csv", f"adv_boosted_bin_{split}_scores.csv",
                   "peak_within_hour", "h2o:gradient_boosted_trees", gbt_bin_params)
        add_branch(graph, f"Adv Boosted Lead {split}", "advanced_inputs",
                   "multiclass_train.csv", f"multiclass_{split}.csv", f"adv_boosted_lead_{split}_scores.csv",
                   "onset_at", "h2o:gradient_boosted_trees", gbt_mc_params)

    ET.indent(root, space="  ")
    out_path = Path("rapidminer/advanced_peak_warning.rmp")
    out_path.parent.mkdir(exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
