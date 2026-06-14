"""CLI entry — build the static Presentation HTML.

Run from project root:

    python -m pipeline.dashboard.presentation.build

Reads m3 / m4 meta JSON + 21 EDA PNGs from ``reports/``, composes the
2-tab page, writes to ``output/``.

The script is idempotent — same-day re-runs overwrite both the dated and
``_latest`` outputs.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

# Allow running as a script from project root.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import paths  # noqa: E402

from . import tab1_findings, tab2_approach  # noqa: E402
from ._html_shell import render_shell  # noqa: E402
from ..data_loader import load_meta  # noqa: E402


# Default to the project's own output/ folder.
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "output"


def build(output_dir: Path | None = None) -> Path:
    """Compose + write the HTML. Returns the path to ``presentation_latest.html``."""
    output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = load_meta()
    m3 = meta["m3"]
    m4 = meta["m4"]

    tab1_html = tab1_findings.render(m3, m4, paths.REPORTS_DIR)
    tab2_html = tab2_approach.render()

    run_date = datetime.now().strftime("%Y-%m-%d")
    html = render_shell(
        tab1_html=tab1_html, tab2_html=tab2_html,
        run_date=run_date,
        champion=m3.get("champion_name", "LR"),
        pr_auc=m4.get("test_metrics", {}).get("pr_auc", 0.5074),
        sanity=m3.get("sanity_status", "FAIL"),
    )

    dated = output_dir / f"presentation_{run_date}.html"
    latest = output_dir / "presentation_latest.html"
    dated.write_text(html, encoding="utf-8")
    latest.write_text(html, encoding="utf-8")
    size_mb = dated.stat().st_size / (1024 * 1024)
    print(f"[presentation] wrote {dated.name} ({size_mb:.2f} MB)")
    print(f"[presentation] also at {latest}")
    return latest


def main() -> int:
    try:
        build()
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[presentation] FAILED: {exc!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
