"""Package the verified Data Quest 2026 project into a clean submission archive."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


INCLUDE_DIRS = ("data", "rapidminer", "results", "tests")
INCLUDE_SUFFIXES = (".py", ".md", ".html", ".txt")


def main():
    root = Path(".").resolve()
    archive = root / "Data_Quest_2026_Complete_Package.zip"
    files = []
    for item in sorted(root.iterdir()):
        if item.is_file() and item.suffix in INCLUDE_SUFFIXES:
            files.append(item)
        elif item.is_dir() and item.name in INCLUDE_DIRS:
            for sub in sorted(item.rglob("*")):
                if sub.is_file() and "__pycache__" not in sub.parts and ".pytest_cache" not in sub.parts:
                    files.append(sub)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zf:
        for file_path in files:
            zf.write(file_path, file_path.relative_to(root))
    print(f"Wrote {archive.name} ({len(files)} files, {archive.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
