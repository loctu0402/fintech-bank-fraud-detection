"""Dashboard rebuild — modular visual layer.

Two deliverables:
- presentation/ — static HTML deck for stakeholders (one-shot build)
- streamlit/    — interactive Streamlit app for fraud-ops (daily run)

Shared:
- theme.py       — MoMo brand colors + Plotly theme + CSS vars
- data_loader.py — DuckDB safe_query + cached frame loaders
- components/    — reusable chart and HTML factories
"""
