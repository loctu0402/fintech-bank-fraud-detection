"""Dated naming, idempotent overwrite, and latest-pointer helpers.

Used by the daily pipeline scripts in `pipeline/`. The training notebook writes
its artifacts directly to fixed names because it is a one-shot run; only the
daily rerun needs the dated + latest pair.

Each artifact ships as two files:

- `name_YYYY-MM-DD.ext` - immutable dated copy (audit + rollback)
- `name_latest.ext`     - pointer overwritten each run (consumed by predict.py / api.py)

Same-day rerun overwrites cleanly - idempotent, no duplicates.

Example:
    >>> p = dated_path("m4_meta", "json", "reports")
    # -> reports/m4_meta_2026-05-11.json
    >>> latest_copy(p)
    # -> reports/m4_meta_latest.json (copy of p)
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

RUN_DATE = datetime.now().strftime("%Y-%m-%d")


def load_threshold(m4_meta_path: str | Path, default: float | None = None) -> float:
    """Read the cost-optimal threshold from `m4_meta.json` or fall back.

    The fallback is `src.triage.DEFAULT_THRESHOLD` unless overridden.
    """
    if default is None:
        from src.triage import DEFAULT_THRESHOLD
        default = DEFAULT_THRESHOLD
    p = Path(m4_meta_path)
    if not p.exists():
        return float(default)
    with open(p, encoding="utf-8") as f:
        return float(json.load(f).get("chosen_threshold", default))


def dated_path(name: str, ext: str, dir_: str | Path) -> str:
    """Build a dated path under `dir_`, creating the directory and clearing any
    prior same-day file. The result is safe to write to directly."""
    dir_ = Path(dir_)
    dir_.mkdir(parents=True, exist_ok=True)
    p = dir_ / f"{name}_{RUN_DATE}.{ext}"
    if p.exists():
        p.unlink()
    return str(p)


def latest_copy(dated_file: str | Path, latest_name: str = None) -> str:
    """Copy a dated artifact to the `_latest` pointer that consumers read from.

    `dated_file` is the path returned by `dated_path()`.
    `latest_name` overrides the base name (default is derived from `dated_file`).
    """
    dated_file = Path(dated_file)
    if latest_name is None:
        stem = dated_file.stem
        if len(stem) > 11 and stem[-11] == "_" and stem[-10:].count("-") == 2:
            latest_name = stem[:-11] + "_latest" + dated_file.suffix
        else:
            latest_name = stem + "_latest" + dated_file.suffix
    latest_path = dated_file.parent / latest_name
    if latest_path.exists():
        latest_path.unlink()
    shutil.copy2(dated_file, latest_path)
    return str(latest_path)


def latest_or_dated(name: str, ext: str, dir_: str | Path) -> str:
    """Resolve an artifact path. Prefers `_latest.ext`, falls back to the
    most recent dated copy, then to an undated legacy file."""
    dir_ = Path(dir_)
    latest = dir_ / f"{name}_latest.{ext}"
    if latest.exists():
        return str(latest)
    candidates = sorted(dir_.glob(f"{name}_*.{ext}"), reverse=True)
    if candidates:
        return str(candidates[0])
    legacy = dir_ / f"{name}.{ext}"
    if legacy.exists():
        return str(legacy)
    raise FileNotFoundError(f"No artifact found for '{name}.{ext}' in {dir_}")
