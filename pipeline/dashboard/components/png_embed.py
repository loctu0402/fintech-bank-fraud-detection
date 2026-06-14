"""Base64 PNG embed helper — makes the Presentation HTML self-contained."""
from __future__ import annotations

import base64
from pathlib import Path


def embed_png(path: Path | str, alt: str | None = None) -> str:
    """Return an ``<img>`` tag with base64-inlined PNG data.

    Used by the Presentation HTML so the file works offline and survives email
    attachment (no broken external links). Falls back to an italic note when
    the source PNG is missing so the rest of the section still renders.
    """
    p = Path(path)
    if not p.exists():
        return f"<p><em>Chart {p.name} not found — run the EDA pipeline first.</em></p>"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    alt_text = alt or p.stem.replace("_", " ")
    return (f"<img class='embed-chart' src='data:image/png;base64,{b64}' "
            f"alt='{alt_text}' loading='lazy'>")
