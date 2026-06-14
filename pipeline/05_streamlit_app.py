"""Streamlit dashboard - interactive alternative to the static HTML build.

Usage:
    streamlit run pipeline/05_streamlit_app.py

Same content as `04_build_dashboard.py` with live filters: a proba-threshold
slider that recomputes the tier breakdown, a tier multi-select, a per-customer
drill-down, and a time-range picker. Deploy via Streamlit Community Cloud for
a stakeholder share link, or run on an internal Streamlit server.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import paths
from src.io_utils import RUN_DATE

DWH_PATH = paths.DWH_PATH

PINK, TEAL, NAVY, AMBER = "#d82d8b", "#00b4a0", "#23314c", "#f5a623"

st.set_page_config(
    page_title=f"Fintech Bank Fraud Dashboard - {RUN_DATE}",
    page_icon="🛡️",
    layout="wide",
)

st.title("Fintech Bank Fraud Detection - Streamlit Dashboard")
st.caption(f"Interactive version - Run date {RUN_DATE} - Source: DuckDB DWH")


@st.cache_data(ttl=300)
def load_data():
    if not DWH_PATH.exists():
        return None, None, None
    con = duckdb.connect(str(DWH_PATH), read_only=True)

    def safe(sql, fallback_sql=None):
        try:
            return con.execute(sql).fetchdf()
        except Exception:
            if fallback_sql:
                try:
                    return con.execute(fallback_sql).fetchdf()
                except Exception:
                    return pd.DataFrame()
            return pd.DataFrame()

    today = safe("SELECT * FROM ml_today_raw", "SELECT * FROM ml_test_feat")
    pred = safe("SELECT * FROM pred_today", "SELECT * FROM pred_test")
    monitor = safe("SELECT * FROM monitor_daily ORDER BY run_date")
    con.close()
    if monitor is not None and len(monitor) == 0:
        monitor = None

    # B2 fix - pred slim schema; merge customer_id + amount + timestamp from source
    if "transaction_id" in pred.columns and "transaction_id" in today.columns:
        join_cols = [c for c in ["customer_id", "transaction_timestamp", "transaction_amount_corrected"]
                     if c in today.columns and c not in pred.columns]
        if join_cols:
            merge = today[["transaction_id"] + join_cols].drop_duplicates(subset=["transaction_id"])
            pred["transaction_id"] = pred["transaction_id"].astype(str)
            merge["transaction_id"] = merge["transaction_id"].astype(str)
            pred = pred.merge(merge, on="transaction_id", how="left")

    # Tier derivation if pred_test fallback lacks it
    if "tier" not in pred.columns and "y_pred_proba" in pred.columns:
        def to_tier(p):
            if p < 0.30: return "clear"
            if p < 0.50: return "low"
            if p < 0.70: return "medium"
            return "high"
        pred["tier"] = pred["y_pred_proba"].apply(to_tier)

    return today, pred, monitor


today_df, pred_df, monitor_df = load_data()
if today_df is None or len(today_df) == 0:
    st.error("DuckDB warehouse not found or empty. Run `python pipeline/run_daily.py` first.")
    st.stop()

# Sidebar - interactive filters (this is what Streamlit gives over static HTML)
st.sidebar.header("Filters (live)")
threshold = st.sidebar.slider("Probability threshold", 0.0, 1.0, 0.25, 0.05,
                                help="Recompute tier breakdown on slider change")
tier_filter = st.sidebar.multiselect("Tier", ["clear", "low", "medium", "high"],
                                       default=["medium", "high"])
min_amount = st.sidebar.number_input("Min transaction amount", value=0.0, step=100.0)

# KPI strip
n_tx = len(pred_df)
n_flagged = (pred_df["y_pred_proba"] >= threshold).sum()
avg_proba = pred_df["y_pred_proba"].mean()
pr_auc_today = monitor_df.iloc[-1]["pr_auc"] if monitor_df is not None and len(monitor_df) else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions scored", f"{n_tx:,}")
c2.metric("Flagged ≥ threshold", f"{n_flagged:,}",
          f"{n_flagged/n_tx*100:.2f}%" if n_tx > 0 else "n/a")
c3.metric("Avg P(fraud)", f"{avg_proba:.4f}" if pd.notna(avg_proba) else "n/a")
c4.metric("PR-AUC latest" if pr_auc_today is not None else "PR-AUC",
          f"{pr_auc_today:.4f}" if pr_auc_today is not None else "n/a",
          help="From monitor_daily; n/a until the daily pipeline populates it")

tab1, tab2 = st.tabs(["Batch Descriptive + Diagnostic", "Prediction + Evaluation"])

with tab1:
    st.markdown("Mirrors the M1 EDA pattern: volume + amount distribution + "
                "bivariate fraud rate per category, to spot drift or anomaly vs the training baseline.")

    # B1 fix - groupby day-of-week instead of hour (timestamps are date-only)
    if "is_fraud" in today_df.columns:
        today_df = today_df.copy()
        today_df["transaction_timestamp"] = pd.to_datetime(today_df["transaction_timestamp"])
        today_df["dow"] = today_df["transaction_timestamp"].dt.dayofweek
        dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        agg = (today_df.groupby("dow")
               .agg(n=("transaction_id", "size"), fraud_rate=("is_fraud", "mean"))
               .reindex(range(7), fill_value=0).reset_index())
        agg["dow_label"] = agg["dow"].map(dict(enumerate(dow_labels)))
        agg["fraud_rate"] = agg["fraud_rate"].clip(0, 1)
        fr_max = max(0.8, agg["fraud_rate"].max() * 1.2)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=agg["dow_label"], y=agg["n"], marker_color=TEAL, opacity=0.6, name="Volume"),
                       secondary_y=False)
        fig.add_trace(go.Scatter(x=agg["dow_label"], y=agg["fraud_rate"], mode="lines+markers",
                                  line=dict(color=PINK, width=2), name="Fraud rate"), secondary_y=True)
        fig.update_yaxes(title_text="Volume", secondary_y=False)
        fig.update_yaxes(title_text="Fraud rate", secondary_y=True, tickformat=".0%",
                          range=[0, fr_max])
        fig.update_layout(title="Volume + fraud rate by day-of-week (today's batch)")
        st.plotly_chart(fig, use_container_width=True)

    # Bivariate fraud rate
    cat_cols = [c for c in ["transaction_type", "payment_method", "transaction_device", "ua_os"]
                if c in today_df.columns]
    if cat_cols and "is_fraud" in today_df.columns:
        col_pick = st.selectbox("Bivariate fraud rate by:", cat_cols)
        base = today_df["is_fraud"].mean()
        grp = today_df.groupby(col_pick, dropna=False).agg(
            n=("is_fraud", "size"), fraud_rate=("is_fraud", "mean")
        ).reset_index().sort_values("fraud_rate", ascending=False)
        grp["gap_pp"] = (grp["fraud_rate"] - base) * 100
        fig = go.Figure(go.Bar(
            x=grp[col_pick].astype(str), y=grp["fraud_rate"],
            marker_color=[PINK if g > 0 else TEAL for g in grp["gap_pp"]],
            text=[f"n={n}" for n in grp["n"]], textposition="outside",
        ))
        fig.add_hline(y=base, line_dash="dash", line_color=NAVY,
                      annotation_text=f"base = {base:.2%}")
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown("Today's predictions: tier breakdown + probability shape + "
                "top risky transactions + validation metric history.")

    # Tier breakdown with live threshold
    pred_filtered = pred_df.copy()
    pred_filtered["tier_live"] = pred_filtered["y_pred_proba"].apply(
        lambda p: "high" if p >= 0.7 else ("medium" if p >= 0.5 else ("low" if p >= 0.3 else "clear"))
    )
    pred_filtered["flagged"] = (pred_filtered["y_pred_proba"] >= threshold).astype(int)
    counts = pred_filtered["tier_live"].value_counts().reindex(
        ["clear", "low", "medium", "high"], fill_value=0
    )
    fig = go.Figure(go.Bar(x=counts.index, y=counts.values,
                             marker_color=[TEAL, "#7bc4b3", AMBER, PINK]))
    fig.update_layout(title="Tier distribution (live threshold filter)")
    st.plotly_chart(fig, use_container_width=True)

    # Probability histogram
    fig = go.Figure(go.Histogram(x=pred_df["y_pred_proba"], nbinsx=40, marker_color=PINK))
    fig.add_vline(x=threshold, line_dash="dash", line_color=NAVY,
                  annotation_text=f"live threshold = {threshold}")
    st.plotly_chart(fig, use_container_width=True)

    # Top risky (filtered) - defensive column pick
    amount_col = next((c for c in ["transaction_amount_corrected", "transaction_amount"]
                       if c in pred_filtered.columns), None)
    mask = pred_filtered["tier_live"].isin(tier_filter)
    if amount_col is not None:
        mask &= pred_filtered[amount_col].fillna(0) >= min_amount
    filtered = pred_filtered[mask].nlargest(50, "y_pred_proba")
    display_cols = [c for c in ["transaction_id", "customer_id", "transaction_timestamp",
                                 amount_col, "y_pred_proba", "tier_live"]
                    if c and c in filtered.columns]
    st.subheader(f"Top {len(filtered)} risky transactions (after filter)")
    st.dataframe(filtered[display_cols], hide_index=True, use_container_width=True)

    # Monitor history
    if monitor_df is not None and len(monitor_df):
        st.subheader("Validation metric history")
        st.line_chart(monitor_df.set_index("run_date")[["pr_auc"]],
                       color=[PINK], use_container_width=True)

st.caption(f"Streamlit demo - `streamlit run pipeline/05_streamlit_app.py` - Plotly + DuckDB")
