"""Builds IEDC_Balaharish_Saravanan.zip: deck, dataset, RapidMiner workflows, code, results, tests and video."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ARCHIVE = Path("IEDC_Balaharish_Saravanan.zip")
DIRS = ("data", "rapidminer", "results", "tests")
ROOT_SUFFIXES = {".py", ".ps1", ".md", ".html", ".txt", ".pptx"}
SKIP_NAMES = {"CONVERSATION_LOG.md", "SUBMISSION_CHECKLIST_IEDC_2026.md", "conversation_transcript.jsonl", "peak_warning_features.csv", "Judging_Walkthrough.mp4",
              "ssm_v5_holdout_weights.pt", "pooled_oos_scores.json", ".jvm_opts.txt"}
SKIP_PARTS = {"__pycache__", ".pytest_cache", "_video_build", "_video_frames"}


def wanted(p):
    return p.is_file() and p.name not in SKIP_NAMES and not SKIP_PARTS & set(p.parts) and p.suffix != ".opts"


def package_files():
    files = [p for p in sorted(Path(".").iterdir()) if wanted(p) and (p.suffix in ROOT_SUFFIXES or p.name == "LICENSE")]
    return files + [p for d in DIRS for p in sorted(Path(d).rglob("*")) if wanted(p)]


def main():
    files = package_files()
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.as_posix())
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        names = z.namelist()
    assert sum(n.endswith(".pptx") for n in names) == 1 and "data/Steel_industry_data.csv" in names
    assert sum(n.endswith(".rmp") for n in names) == 11
    print(f"{ARCHIVE}: {len(names)} files, {ARCHIVE.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
