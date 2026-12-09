"""Package vanguard-ai into a clean, lightweight zip archive ready for 1-click Google Drive / Colab upload."""

from __future__ import annotations

import zipfile
from pathlib import Path

EXCLUDE_DIRS = {".venv", "__pycache__", ".pytest_cache", "checkpoints", "dist", ".git", "vanguard_ai.egg-info"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".pt", ".tmp"}


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dist_dir / "vanguard-ai.zip"

    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(root)
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue
            if path.suffix in EXCLUDE_SUFFIXES:
                continue
            zf.write(path, arcname=Path("vanguard-ai") / rel)
            file_count += 1

    size_kb = zip_path.stat().st_size / 1024.0
    print(f"Packaged {file_count} files into {zip_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
