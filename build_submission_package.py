"""Package the verified CHRONOS-STEEL v3 Siemens Data Quest 2026 project into a clean submission archive."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

INCLUDE_DIRS = ("data", "rapidminer", "results", "tests")
INCLUDE_SUFFIXES = (".py", ".md", ".html", ".txt")
INCLUDE_EXTRA_FILES = ("LICENSE",)
EXCLUDE_NAMES = {".jvm_opts.txt", "peak_warning_features.csv", "CONVERSATION_LOG.md", "conversation_transcript.jsonl"}
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", "_video_build", ".git"}


def main():
    root = Path(".").resolve()
    archive = root / "Data_Quest_2026_Complete_Package.zip"
    files = []
    for item in sorted(root.iterdir()):
        if item.is_file() and item.name not in EXCLUDE_NAMES and (item.suffix in INCLUDE_SUFFIXES or item.name in INCLUDE_EXTRA_FILES):
            files.append(item)
        elif item.is_dir() and item.name in INCLUDE_DIRS:
            for sub in sorted(item.rglob("*")):
                if (
                    sub.is_file()
                    and sub.name not in EXCLUDE_NAMES
                    and not (EXCLUDE_PARTS & set(sub.parts))
                ):
                    files.append(sub)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in files:
            zf.write(file_path, file_path.relative_to(root))
    size_mb = archive.stat().st_size / (1024 * 1024)
    print(f"Wrote {archive.name} ({len(files)} files, {archive.stat().st_size} bytes / {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
