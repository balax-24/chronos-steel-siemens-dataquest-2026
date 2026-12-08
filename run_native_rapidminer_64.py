"""Export 64-feature causal datasets and execute all native Siemens RapidMiner AI Studio processes."""

import csv
import subprocess
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from build_advanced_rapidminer import add_roles, main as build_adv_rmp, win_path
from build_native_suite import main as build_suite_rmps
from build_rapidminer import connect, operator
from peak_warning import TRAIN_END, VALIDATION_END, build_period
from physics_engine import (
    PHYSICS_FEATURES,
    build_causal_base_matrix,
    load_full_telemetry,
    with_fold_priors,
)
from walk_forward import MONTHS, fold_periods

RM_HOME_WIN = r"C:\Program Files\RapidMiner\AI Studio 2609.0000.0002"
JAVA_WSL = Path("/mnt/c/Program Files/RapidMiner/AI Studio 2609.0000.0002/jre/bin/java.exe")


def row_indices(rows, t_to_i):
    return np.asarray([t_to_i[datetime.fromisoformat(r["issue_time"])] for r in rows], dtype=int)


def onset_label(row) -> str:
    if not row["onset_time"]:
        return "none"
    lead = int(
        (datetime.fromisoformat(row["onset_time"]) - datetime.fromisoformat(row["issue_time"])).total_seconds() / 60
    )
    return f"m{lead}"


def write_pair_csvs(bin_path: Path, mc_path: Path, rows, feat_slice: np.ndarray) -> None:
    bin_fields = ["row_id", *PHYSICS_FEATURES, "peak_within_hour"]
    mc_fields = ["row_id", *PHYSICS_FEATURES, "onset_at"]
    with bin_path.open("w", newline="", encoding="utf-8") as bf, \
         mc_path.open("w", newline="", encoding="utf-8") as mf:
        bw = csv.DictWriter(bf, fieldnames=bin_fields)
        mw = csv.DictWriter(mf, fieldnames=mc_fields)
        bw.writeheader()
        mw.writeheader()
        for k, (r, vec) in enumerate(zip(rows, feat_slice, strict=True)):
            base = {"row_id": k, **{fn: round(float(v), 8) for fn, v in zip(PHYSICS_FEATURES, vec, strict=True)}}
            bw.writerow({**base, "peak_within_hour": r["peak_within_hour"]})
            mw.writerow({**base, "onset_at": onset_label(r)})


def export_all_64_inputs() -> Path:
    times, usage, telemetry = load_full_telemetry()
    t_to_i = {t: idx for idx, t in enumerate(times)}
    base_mat = build_causal_base_matrix(times, usage, telemetry)

    # 1. Locked Holdout splits (priors fit strictly on Jan-Aug training!)
    tr_end, val_end = times.index(TRAIN_END), times.index(VALIDATION_END)
    thresh_ho = float(np.quantile(usage[:tr_end], 0.95, method="inverted_cdf"))
    ho_mat = with_fold_priors(base_mat, times, usage, tr_end, thresh_ho)

    tr_rows, _ = build_period(times, usage, thresh_ho, 0, tr_end)
    va_rows, _ = build_period(times, usage, thresh_ho, tr_end, val_end)
    te_rows, _ = build_period(times, usage, thresh_ho, val_end, len(times))

    adv_dir = Path("rapidminer/advanced_inputs")
    adv_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in (("train", tr_rows), ("validation", va_rows), ("test", te_rows)):
        idx = row_indices(rows, t_to_i)
        write_pair_csvs(
            adv_dir / f"binary_{split_name}.csv",
            adv_dir / f"multiclass_{split_name}.csv",
            rows,
            ho_mat[idx],
        )
    print(f"Exported 64-feature Holdout CSVs to {adv_dir}")

    # 2. Walk-Forward May-Oct 64-feature splits + RMP
    wf_dir = Path("rapidminer/walk_forward_64")
    wf_dir.mkdir(parents=True, exist_ok=True)
    root = ET.Element("process", version="12.2.2")
    main_op = operator(root, "64-Feature Walk-Forward RapidMiner H2O Suite", "process")
    graph = ET.SubElement(main_op, "process", expanded="true")

    gbt_bin_params = {
        "number_of_trees": 130, "maximal_depth": 3, "min_rows": 45,
        "learning_rate": 0.045, "early_stopping": "false",
        "reproducible": "true", "maximum_number_of_threads": 4,
    }
    gbt_mc_params = {
        "distribution": "multinomial", "number_of_trees": 130, "maximal_depth": 3,
        "min_rows": 45, "learning_rate": 0.045, "early_stopping": "false",
        "reproducible": "true", "maximum_number_of_threads": 4,
    }

    for m in MONTHS:
        tr, cal, sc, thresh_m = fold_periods(times, usage, m)
        tr_r, _, _, cal_start = tr
        cal_r, _, _, _ = cal
        sc_r, _, _, _ = sc
        cal_start_idx = times.index(cal_start)
        fold_mat = with_fold_priors(base_mat, times, usage, cal_start_idx, thresh_m)

        for part, r_list in (("train", tr_r), ("cal", cal_r), ("score", sc_r)):
            idx = row_indices(r_list, t_to_i)
            write_pair_csvs(
                wf_dir / f"m{m:02d}_bin_{part}.csv",
                wf_dir / f"m{m:02d}_mc_{part}.csv",
                r_list,
                fold_mat[idx],
            )

        for kind, lbl, params in (
            ("bin", "peak_within_hour", gbt_bin_params),
            ("mc", "onset_at", gbt_mc_params),
        ):
            for part in ("cal", "score"):
                pfx = f"M{m:02d} {kind} {part}"
                op_tr, op_sc = f"{pfx} tr", f"{pfx} sc"
                rl_tr, rl_sc = f"{pfx} tr_rl", f"{pfx} sc_rl"
                op_fit, op_app, op_out = f"{pfx} fit", f"{pfx} app", f"{pfx} out"

                operator(graph, op_tr, "read_csv", csv_file=win_path(wf_dir / f"m{m:02d}_{kind}_train.csv"),
                         column_separators=",", use_header_row="true")
                operator(graph, op_sc, "read_csv", csv_file=win_path(wf_dir / f"m{m:02d}_{kind}_{part}.csv"),
                         column_separators=",", use_header_row="true")
                for nm in (rl_tr, rl_sc):
                    r_node = operator(graph, nm, "blending:set_role")
                    add_roles(r_node, lbl, "row_id")
                operator(graph, op_fit, "h2o:gradient_boosted_trees", **params)
                operator(graph, op_app, "apply_model")
                operator(graph, op_out, "write_csv",
                         csv_file=win_path(wf_dir / f"m{m:02d}_{kind}_{part}_scores.csv"),
                         column_separator=",", write_attribute_names="true")

                connect(graph, op_tr, "output", rl_tr, "example set input")
                connect(graph, op_sc, "output", rl_sc, "example set input")
                connect(graph, rl_tr, "example set output", op_fit, "training set")
                connect(graph, op_fit, "model", op_app, "model")
                connect(graph, rl_sc, "example set output", op_app, "unlabelled data")
                connect(graph, op_app, "labelled data", op_out, "input")

    ET.indent(root, space="  ")
    wf_rmp = wf_dir / "walk_forward_64.rmp"
    ET.ElementTree(root).write(wf_rmp, encoding="utf-8", xml_declaration=True)
    print(f"Exported 64-feature Walk-Forward CSVs and {wf_rmp}")
    return wf_rmp


def run_rmp_process(rmp_path: Path, log_path: Path) -> None:
    if not JAVA_WSL.exists():
        raise FileNotFoundError(f"RapidMiner JRE not found at {JAVA_WSL}")
    rmp_win = win_path(rmp_path)
    cp = f"{RM_HOME_WIN}\\lib\\*"
    opt_res = subprocess.run(
        [str(JAVA_WSL), "-cp", cp, "com.rapidminer.launcher.JVMOptionBuilder", "-f", rmp_win],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    opts = [tok for tok in opt_res.stdout.replace("\r", " ").split() if tok]
    opt_file = rmp_path.parent / f".jvm_{rmp_path.stem}.opts"
    opt_file.write_text("\n".join(opts) + "\n", encoding="utf-8")
    opt_win = f"@{win_path(opt_file)}"

    print(f"Executing native Siemens RapidMiner AI Studio process: {rmp_path} ...")
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.run(
            [str(JAVA_WSL), opt_win, "-cp", cp, "com.rapidminer.launcher.CommandLineLauncher", "-f", rmp_win],
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    opt_file.unlink(missing_ok=True)
    log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
    if proc.returncode != 0 or "Process finished successfully" not in log_txt:
        tail = "\n".join(log_txt.splitlines()[-35:])
        raise RuntimeError(f"RapidMiner failed on {rmp_path} (rc={proc.returncode}):\n{tail}")
    print(f"  SUCCESS: {rmp_path.name}")


def main() -> None:
    wf_rmp = export_all_64_inputs()
    build_adv_rmp()
    build_suite_rmps()

    suite_dir = Path("rapidminer/native_suite")
    run_rmp_process(suite_dir / "01_native_prep_and_audit.rmp", suite_dir / "stage1_run.log")
    run_rmp_process(suite_dir / "02_native_multi_family_automodel.rmp", suite_dir / "stage2_run.log")
    run_rmp_process(suite_dir / "03_native_ensemble_scoring.rmp", suite_dir / "stage3_run.log")
    run_rmp_process(wf_rmp, wf_rmp.parent / "wf64_run.log")


if __name__ == "__main__":
    main()
