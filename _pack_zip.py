"""Build the release ZIP.

Excludes virtual envs, caches, and editor scratch; includes the executed
notebook, the trained model, and the chart artifacts so a reader sees
the result without running the pipeline.

Usage:
    python _pack_zip.py [--out <path>]
"""
import argparse
import datetime
import zipfile
from pathlib import Path

EXCLUDE_DIRS = {".venv", "venv", "__pycache__", ".git", ".pytest_cache", ".ipynb_checkpoints"}
EXCLUDE_EXTS = {".pyc", ".pyo"}
EXCLUDE_NAMES = {".DS_Store", "Thumbs.db"}


def iter_files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix in EXCLUDE_EXTS or path.name in EXCLUDE_NAMES:
            continue
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        if path.name.startswith("."):  # dotfiles like .env, .DS_Store, .gitignore stays via explicit allow
            if path.name not in {".gitignore", ".gitattributes"}:
                continue
        yield path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None, help="Output ZIP path")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    stamp = datetime.date.today().isoformat()
    out_path = Path(args.out) if args.out else root.parent / f"fintech-bank-fraud-detection_{stamp}.zip"

    n = 0
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in iter_files(root):
            arc = path.relative_to(root.parent)
            zf.write(path, arcname=str(arc))
            n += 1

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({n:,} files, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
