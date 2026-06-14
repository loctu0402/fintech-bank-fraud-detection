"""DuckDB readers shared by Presentation HTML and Streamlit dashboard.

Responsibilities:
- Open the warehouse read-only (never touch upstream).
- Provide ``safe_query`` so a missing monitor_daily table never crashes.
- Merge slim ``pred_today`` schema with ``ml_today_raw`` to populate
  customer_id + amount + timestamp (fixes bug B2 from the handoff doc).
- Defensive tier derivation when the fallback ``pred_test`` table lacks it.
- Read m3 / m4 meta JSON with empty-dict fallback.

All loaders are pure functions — call from build script or wrap in
``@st.cache_data`` from the Streamlit app.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

# Allow ``python -m pipeline.dashboard.presentation.build`` from project root.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import paths  # noqa: E402


def _to_tier(p: float) -> str:
    """4-tier mapping consistent with M4 operational layer."""
    if p < 0.30:
        return "clear"
    if p < 0.50:
        return "low"
    if p < 0.70:
        return "medium"
    return "high"


def safe_query(con: duckdb.DuckDBPyConnection, sql: str,
                fallback_sql: Optional[str] = None) -> pd.DataFrame:
    """Run SQL with a fallback query when the primary table is missing.

    Returns an empty DataFrame when both fail — callers must check ``len(df)``.
    Never raises on missing tables; callers decide how to render n/a state.
    """
    try:
        return con.execute(sql).fetchdf()
    except Exception:
        if fallback_sql is None:
            return pd.DataFrame()
        try:
            return con.execute(fallback_sql).fetchdf()
        except Exception:
            return pd.DataFrame()


def _merge_pred_with_source(pred: pd.DataFrame, today: pd.DataFrame) -> pd.DataFrame:
    """Fix B2 — pred_today has slim schema; enrich with customer + amount + timestamp.

    The scoring stage writes only ``transaction_id``, ``y_pred_proba``,
    ``y_pred_class``, ``tier`` to keep prediction tables small. The dashboard
    needs the source-row columns for the top-risky table; we join them back.
    """
    if "transaction_id" not in pred.columns or "transaction_id" not in today.columns:
        return pred

    wanted = ["customer_id", "transaction_timestamp", "transaction_amount_corrected"]
    join_cols = [c for c in wanted if c in today.columns and c not in pred.columns]
    if not join_cols:
        return pred

    merge = today[["transaction_id"] + join_cols].drop_duplicates(subset=["transaction_id"])
    pred = pred.copy()
    pred["transaction_id"] = pred["transaction_id"].astype(str)
    merge["transaction_id"] = merge["transaction_id"].astype(str)
    return pred.merge(merge, on="transaction_id", how="left")


def _ensure_tier_and_class(pred: pd.DataFrame) -> pd.DataFrame:
    """Defensive derivation when the pred fallback lacks ``tier`` / ``y_pred_class``."""
    if "y_pred_proba" not in pred.columns:
        return pred
    pred = pred.copy()
    if "tier" not in pred.columns:
        pred["tier"] = pred["y_pred_proba"].apply(_to_tier)
    if "y_pred_class" not in pred.columns:
        pred["y_pred_class"] = (pred["y_pred_proba"] >= 0.5).astype(int)
    return pred


def _fill_sentinels(pred: pd.DataFrame) -> pd.DataFrame:
    """Last-resort sentinels so the table can still render."""
    pred = pred.copy()
    for col, default in [
        ("customer_id", "-"),
        ("transaction_amount_corrected", 0.0),
        ("transaction_timestamp", pd.Timestamp("2026-05-11")),
    ]:
        if col not in pred.columns:
            pred[col] = default
    return pred


def load_warehouse(dwh_path: Optional[Path] = None) -> dict:
    """Open the warehouse + load the three frames the dashboard needs.

    Returns a dict with ``today_df``, ``pred_df``, ``monitor_df`` keys.
    ``monitor_df`` is ``None`` when the monitor table is missing or empty
    (so the KPI can render "n/a" instead of crashing — fixes B3).
    """
    dwh_path = dwh_path or paths.DWH_PATH
    if not Path(dwh_path).exists():
        return {"today_df": pd.DataFrame(), "pred_df": pd.DataFrame(),
                "monitor_df": None}

    con = duckdb.connect(str(dwh_path), read_only=True)
    try:
        today_df = safe_query(con, "SELECT * FROM ml_today_raw",
                               "SELECT * FROM ml_test_feat")
        pred_df = safe_query(con, "SELECT * FROM pred_today",
                              "SELECT * FROM pred_test")
        monitor_df = safe_query(con, "SELECT * FROM monitor_daily ORDER BY run_date")
    finally:
        con.close()

    if monitor_df is None or len(monitor_df) == 0:
        monitor_df = None

    pred_df = _ensure_tier_and_class(pred_df)
    pred_df = _merge_pred_with_source(pred_df, today_df)
    pred_df = _fill_sentinels(pred_df)

    return {"today_df": today_df, "pred_df": pred_df, "monitor_df": monitor_df}


def load_meta() -> dict:
    """Read m3 + m4 meta JSON. Returns empty dicts when files are missing."""
    def _read(p: Path) -> dict:
        if not p.exists():
            return {}
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    return {
        "m3": _read(paths.M3_META_JSON),
        "m4": _read(paths.M4_META_JSON),
    }
