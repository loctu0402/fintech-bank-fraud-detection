"""MoMo brand theme — shared by Presentation HTML and Streamlit dashboard.

Single source of truth for colors, fonts, and Plotly layout defaults so the
two deliverables look like siblings, not strangers.
"""
from __future__ import annotations

# Brand palette
PINK = "#d82d8b"     # primary accent — fraud signals, alerts
TEAL = "#00b4a0"     # secondary accent — healthy / non-fraud
NAVY = "#23314c"     # text, headers, neutral
CREAM = "#fdf6ee"    # page background
AMBER = "#f5a623"    # medium-tier warning
RED = "#dc2626"      # high-tier / FAIL signal
GREEN = "#16a34a"    # PASS / clear-tier signal
BLUE = "#2563eb"     # factual / informational rule-box accent

# Tier color map — used in both Plotly bars and tier badge spans
TIER_COLORS = {
    "clear": TEAL,
    "low": "#7bc4b3",
    "medium": AMBER,
    "high": PINK,
}

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'IBM Plex Mono', Consolas, monospace"

# Plotly theme — applied via fig.update_layout(**PLOTLY_LAYOUT)
PLOTLY_LAYOUT = dict(
    template="simple_white",
    font=dict(family=FONT_SANS, color=NAVY, size=12),
    hoverlabel=dict(bgcolor="white", bordercolor=NAVY, font=dict(color=NAVY)),
    margin=dict(l=50, r=30, t=60, b=50),
    paper_bgcolor="white",
    plot_bgcolor="white",
)


def apply_plotly_theme(fig, height: int = 420):
    """Apply the MoMo Plotly theme in place + set height. Returns the fig."""
    fig.update_layout(height=height, **PLOTLY_LAYOUT)
    return fig


# CSS variables — injected once into the Presentation HTML <head>.
# Streamlit picks up the same colors from the Python constants above.
CSS_VARS = f"""
:root {{
  --pink: {PINK};
  --teal: {TEAL};
  --navy: {NAVY};
  --cream: {CREAM};
  --amber: {AMBER};
  --red: {RED};
  --green: {GREEN};
  --blue: {BLUE};
  --font-sans: {FONT_SANS};
  --font-mono: {FONT_MONO};
}}
"""
