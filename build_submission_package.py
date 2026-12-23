"""Package the verified CHRONOS-STEEL v5 (Grandmaster Research Edition) IEDC Summit 2026
submission into the exact mandatory archive name: `IEDC_Balaharish_Saravanan.zip`.

Includes:
  - Editable 20-Slide PPTX: CHRONOS_STEEL_v5_IEDC_Summit_2026.pptx (12 embedded 300-DPI figures)
  - Real Dataset: data/Steel_industry_data.csv
  - All 10 Executed RapidMiner .rmp workflows (incl. 00_pure_rapidminer_end_to_end.rmp & 05_v5_unsupervised_regime_anomaly.rmp)
  - Full Python/CUDA/SciPy source code, 341 KB TorchScript edge artifact, JSON proofs, 12 high-DPI figures
  - Interactive Offline Command Center v5, Printable 2-Page Executive Brief & 5-15 min YouTube Demo Video
"""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

INCLUDE_DIRS = ("data", "rapidminer", "results", "tests")
INCLUDE_SUFFIXES = (".py", ".md", ".html", ".txt", ".pptx")
INCLUDE_EXTRA_FILES = ("LICENSE",)
EXCLUDE_NAMES = {
    ".jvm_opts.txt",
    "peak_warning_features.csv",
    "CONVERSATION_LOG.md",
    "conversation_transcript.jsonl",
    "Judging_Walkthrough.mp4",  # superseded by 5-15 min IEDC_Summit_2026_Demo_Video.mp4
    "CHRONOS_STEEL_v4_IEDC_Summit_2026.pptx",  # superseded by 20-slide v5 PPTX
    "ssm_v5_holdout_weights.pt",  # raw checkpoint; edge TorchScript .ts IS included!
}
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", "_video_build", "_iedc_vid_tmp", ".git"}


def main():
    root = Path(".").resolve()
    archive = root / "IEDC_Balaharish_Saravanan.zip"
    files = []
    for item in sorted(root.iterdir()):
        if (
            item.is_file()
            and item.name not in EXCLUDE_NAMES
            and (item.suffix in INCLUDE_SUFFIXES or item.name in INCLUDE_EXTRA_FILES)
        ):
            files.append(item)
        elif item.is_dir() and item.name in INCLUDE_DIRS:
            for sub in sorted(item.rglob("*")):
                if (
                    sub.is_file()
                    and sub.name not in EXCLUDE_NAMES
                    and not (EXCLUDE_PARTS & set(sub.parts))
                ):
                    files.append(sub)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in files:
            zf.write(file_path, file_path.relative_to(root))
    size_mb = archive.stat().st_size / (1024 * 1024)
    print(f"Wrote {archive.name} ({len(files)} files, {archive.stat().st_size} bytes / {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
