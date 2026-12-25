"""Generate an AI Studio process for native model training and scoring."""

from pathlib import Path
from xml.etree import ElementTree as ET


def operator(process, name, kind, **parameters):
    node = ET.SubElement(process, "operator", {
        "activated": "true", "class": kind, "compatibility": "12.2.2",
        "expanded": "true", "name": name,
    })
    for key, value in parameters.items():
        ET.SubElement(node, "parameter", key=key, value=str(value))
    return node


def connect(process, source, source_port, target, target_port):
    ET.SubElement(process, "connect", {
        "from_op": source, "from_port": source_port,
        "to_op": target, "to_port": target_port,
    })


def place(process, rows, x0=45, y0=34, dx=145, dy=110):
    """Store canvas positions so Studio opens the process as a readable diagram. None leaves a cell empty."""
    at = {name: (x0 + dx * c, y0 + dy * r) for r, row in enumerate(rows) for c, name in enumerate(row) if name}
    for op in process.findall("operator"):
        x, y = at.pop(op.get("name"))
        op.attrib.update(x=str(x), y=str(y), width="90", height="68")
    assert not at, f"unknown operators: {list(at)}"


def main():
    directory = Path("rapidminer").resolve()
    root = ET.Element("process", version="12.2.2")
    main_operator = operator(root, "Peak warning", "process")
    graph = ET.SubElement(main_operator, "process", expanded="true")
    for label, learner in (("Logistic", "h2o:logistic_regression"), ("Boosted", "h2o:gradient_boosted_trees")):
        for split in ("validation", "test"):
            prefix = f"{label} {split}"
            train, score = f"{prefix} training data", f"{prefix} scoring data"
            train_role, score_role = f"{prefix} training label", f"{prefix} scoring label"
            fit, apply, save = f"{prefix} learner", f"{prefix} score", f"{prefix} export"
            for name, filename in ((train, "train"), (score, split)):
                operator(graph, name, "read_csv", csv_file=directory / "inputs" / f"{filename}.csv",
                         column_separators=",", use_header_row="true")
            for name in (train_role, score_role):
                operator(graph, name, "set_role", attribute_name="peak_within_hour", target_role="label")
            parameters = {
                "number_of_trees": 120, "maximal_depth": 4, "min_rows": 40,
                "early_stopping": "false", "reproducible": "true",
                "maximum_number_of_threads": 2,
            } if label == "Boosted" else {}
            operator(graph, fit, learner, **parameters)
            operator(graph, apply, "apply_model")
            operator(graph, save, "write_csv",
                     csv_file=directory / f"{label.lower()}_{split}_scores.csv", column_separator=",",
                     write_attribute_names="true")
            connect(graph, train, "output", train_role, "example set input")
            connect(graph, score, "output", score_role, "example set input")
            connect(graph, train_role, "example set output", fit, "training set")
            connect(graph, fit, "model", apply, "model")
            connect(graph, score_role, "example set output", apply, "unlabelled data")
            connect(graph, apply, "labelled data", save, "input")
    ET.indent(root, space="  ")
    directory.mkdir(exist_ok=True)
    ET.ElementTree(root).write(directory / "peak_warning.rmp", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main()
