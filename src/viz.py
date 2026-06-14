"""Plotly chart helpers - interactive versions of the M1/M4 stakeholder charts.

Each helper returns a `plotly.graph_objects.Figure` with hover tooltips formatted
for business reading (rate + n + base-rate gap, not raw column names).

Used by the Interactive Charts section in `fraud_analysis.ipynb`. The
matplotlib PNG versions in `reports/` remain the authoritative artifacts.
"""
import json

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go

PINK, TEAL, NAVY, AMBER = "#d82d8b", "#00b4a0", "#23314c", "#f5a623"


def _apply_theme(fig: go.Figure, title: str, xaxis: str, yaxis: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=NAVY)),
        xaxis_title=xaxis,
        yaxis_title=yaxis,
        template="simple_white",
        hoverlabel=dict(bgcolor="white", bordercolor=NAVY, font=dict(color=NAVY)),
        margin=dict(l=60, r=30, t=60, b=60),
        height=480,
    )
    return fig


def bivar_categorical_plotly(csv_path: str, title: str = "Fraud rate by category") -> go.Figure:
    """Bar chart: fraud rate per category, hover shows n + observed rate + base-rate gap."""
    df = pd.read_csv(csv_path)
    rate_col = next((c for c in ["fraud_rate", "observed_rate", "is_fraud"] if c in df.columns), None)
    n_col = next((c for c in ["n", "count", "size"] if c in df.columns), None)
    cat_col = df.columns[0]
    if rate_col is None or n_col is None:
        raise ValueError(f"Expected rate + n columns in {csv_path}; got {list(df.columns)}")

    df = df.sort_values(rate_col, ascending=False)
    base_rate = (df[rate_col] * df[n_col]).sum() / df[n_col].sum()
    df["gap_pp"] = (df[rate_col] - base_rate) * 100

    base_pct = f"{base_rate*100:.2f}%"
    fig = go.Figure(go.Bar(
        x=df[cat_col].astype(str),
        y=df[rate_col],
        marker_color=[PINK if g > 0 else TEAL for g in df["gap_pp"]],
        customdata=np.stack([df[n_col], df["gap_pp"]], axis=-1),
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Fraud rate: %{y:.2%}<br>"
            "n = %{customdata[0]:,}<br>"
            f"vs base {base_pct}: " + "%{customdata[1]:+.2f}pp"
            "<extra></extra>"
        ),
    ))
    fig.add_hline(y=base_rate, line_dash="dash", line_color=NAVY,
                  annotation_text=f"base = {base_rate:.2%}", annotation_position="top right")
    return _apply_theme(fig, title, cat_col, "Fraud rate")


def pr_roc_plotly(dwh_path: str, meta_path: str) -> go.Figure:
    """PR curve + ROC curve (2 panels) from DuckDB pred_test table.

    Hover on PR: threshold + precision + recall.
    Hover on ROC: threshold + FPR + TPR.
    """
    from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score
    from plotly.subplots import make_subplots

    con = duckdb.connect(dwh_path, read_only=True)
    df = con.execute("SELECT y_true, y_pred_proba AS y_proba FROM pred_test").fetchdf()
    con.close()
    y_true, y_proba = df["y_true"].values, df["y_proba"].values

    p, r, t_pr = precision_recall_curve(y_true, y_proba)
    fpr, tpr, t_roc = roc_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    # precision_recall_curve returns p/r of length len(t)+1 - align by trimming
    p, r = p[:-1], r[:-1]

    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"PR curve (AP = {ap:.3f})",
                                                         f"ROC curve (AUC = {auc:.3f})"))
    fig.add_trace(go.Scatter(
        x=r, y=p, mode="lines", line=dict(color=PINK, width=2), name="PR",
        customdata=t_pr,
        hovertemplate="threshold=%{customdata:.3f}<br>recall=%{x:.3f}<br>precision=%{y:.3f}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines", line=dict(color=TEAL, width=2), name="ROC",
        customdata=t_roc,
        hovertemplate="threshold=%{customdata:.3f}<br>FPR=%{x:.3f}<br>TPR=%{y:.3f}<extra></extra>",
    ), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                              line=dict(color="gray", dash="dash", width=1),
                              name="random", showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="Recall", row=1, col=1, range=[0, 1])
    fig.update_yaxes(title_text="Precision", row=1, col=1, range=[0, 1])
    fig.update_xaxes(title_text="FPR", row=1, col=2, range=[0, 1])
    fig.update_yaxes(title_text="TPR", row=1, col=2, range=[0, 1])
    fig.update_layout(template="simple_white", height=480, showlegend=False,
                      hoverlabel=dict(bgcolor="white", bordercolor=NAVY, font=dict(color=NAVY)))
    return fig


def threshold_sweep_plotly(meta_path: str) -> go.Figure:
    """Threshold sweep: precision + recall + F1 + expected_cost vs threshold."""
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    sweep = pd.DataFrame(meta["threshold_sweep"])
    chosen = meta.get("chosen_threshold")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sweep["threshold"], y=sweep["precision"],
                              name="Precision", line=dict(color=PINK, width=2),
                              hovertemplate="thr=%{x:.2f}<br>precision=%{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=sweep["threshold"], y=sweep["recall"],
                              name="Recall", line=dict(color=TEAL, width=2),
                              hovertemplate="thr=%{x:.2f}<br>recall=%{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=sweep["threshold"], y=sweep["f1"],
                              name="F1", line=dict(color=NAVY, width=2, dash="dot"),
                              hovertemplate="thr=%{x:.2f}<br>f1=%{y:.3f}<extra></extra>"))
    # Secondary axis: expected cost (normalize to [0,1] for overlay readability)
    max_cost = sweep["expected_cost"].max() or 1
    fig.add_trace(go.Scatter(x=sweep["threshold"], y=sweep["expected_cost"] / max_cost,
                              name="Expected cost (norm)", line=dict(color=AMBER, width=2, dash="dash"),
                              customdata=sweep["expected_cost"],
                              hovertemplate="thr=%{x:.2f}<br>cost=%{customdata:,.0f}<extra></extra>"))
    if chosen is not None:
        fig.add_vline(x=chosen, line_dash="dash", line_color=NAVY,
                      annotation_text=f"chosen = {chosen}", annotation_position="top")
    return _apply_theme(fig, "Threshold sweep (Precision / Recall / F1 / Cost)",
                        "Decision threshold", "Metric value")


def fraud_rate_time_plotly(parquet_path: str, freq: str = "W") -> go.Figure:
    """Time series: fraud rate over time at chosen frequency (default weekly)."""
    df = pd.read_parquet(parquet_path, columns=["transaction_timestamp", "is_fraud"])
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
    agg = (df.set_index("transaction_timestamp")
             .resample(freq)["is_fraud"]
             .agg(["mean", "count"])
             .rename(columns={"mean": "fraud_rate", "count": "n"})
             .reset_index())

    fig = go.Figure(go.Scatter(
        x=agg["transaction_timestamp"], y=agg["fraud_rate"],
        mode="lines+markers", line=dict(color=PINK, width=2),
        marker=dict(size=6, color=PINK),
        customdata=agg["n"],
        hovertemplate="%{x|%Y-%m-%d}<br>fraud rate=%{y:.2%}<br>n=%{customdata:,}<extra></extra>",
    ))
    fig.add_hline(y=df["is_fraud"].mean(), line_dash="dash", line_color=NAVY,
                  annotation_text=f"overall = {df['is_fraud'].mean():.2%}",
                  annotation_position="top right")
    return _apply_theme(fig, f"Fraud rate over time (freq={freq})", "Date", "Fraud rate")


def shap_top_plotly(meta_path: str, top_k: int = 15) -> go.Figure:
    """SHAP top contributors - placeholder reading from m4_meta if SHAP values cached.

    Currently m4_meta.json does not persist SHAP arrays (only PNG). This helper
    returns an empty figure with a hint if SHAP data missing - keeps section
    runnable without crashing.
    """
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    shap_rows = meta.get("shap_top")
    if not shap_rows:
        fig = go.Figure()
        fig.add_annotation(
            text=("SHAP top values not persisted in m4_meta.json - "
                  "see `reports/m4_shap_top.png` for the static version."),
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=13, color=NAVY),
        )
        return _apply_theme(fig, "SHAP top contributors (static fallback)", "", "")

    sdf = pd.DataFrame(shap_rows).head(top_k).sort_values("mean_abs_shap")
    fig = go.Figure(go.Bar(
        x=sdf["mean_abs_shap"], y=sdf["feature"], orientation="h",
        marker_color=PINK,
        hovertemplate="<b>%{y}</b><br>mean|SHAP|=%{x:.4f}<extra></extra>",
    ))
    return _apply_theme(fig, f"SHAP top {top_k} contributors", "mean |SHAP|", "Feature")
