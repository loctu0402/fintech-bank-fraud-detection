"""Reusable Plotly chart factories.

Each function takes a frame, returns a ``plotly.graph_objects.Figure`` already
themed via ``apply_plotly_theme``. The Streamlit app calls them directly via
``st.plotly_chart``; the Presentation HTML wraps them with ``pio.to_html``.

All charts defensively clip / clamp ranges so a category with 0 fraud rows
cannot blow the y-axis past 100% (fix B1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..theme import PINK, TEAL, NAVY, AMBER, TIER_COLORS, apply_plotly_theme

DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ---------- Tab 1 - batch descriptive ------------------------------------------------

def volume_and_fraud_by_dow(today_df: pd.DataFrame) -> go.Figure:
    """Volume bars + fraud-rate line by day-of-week (B1-safe).

    Timestamps in this dataset are date-only - grouping by hour produces a
    single hour=0 bucket which then artefacts on the secondary % axis. Group
    by ``dayofweek`` and clip the rate to ``[0, 1]`` so the axis never blows up.
    """
    df = today_df.copy()
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"])
    df["dow"] = df["transaction_timestamp"].dt.dayofweek

    has_label = "is_fraud" in df.columns
    agg_dict = {"n": ("transaction_id", "size")}
    if has_label:
        agg_dict["fraud_rate"] = ("is_fraud", "mean")
    agg = (df.groupby("dow")
             .agg(**agg_dict)
             .reindex(range(7), fill_value=0)
             .reset_index())
    agg["dow_label"] = agg["dow"].map(dict(enumerate(DOW_LABELS)))

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=agg["dow_label"], y=agg["n"],
        marker_color=TEAL, opacity=0.65, name="Volume",
        hovertemplate="<b>%{x}</b><br>n = %{y:,}<extra></extra>",
    ), secondary_y=False)
    if has_label:
        fr = agg["fraud_rate"].clip(0, 1)
        fr_max = max(0.8, float(fr.max()) * 1.2)
        fig.add_trace(go.Scatter(
            x=agg["dow_label"], y=fr, mode="lines+markers", name="Fraud rate",
            line=dict(color=PINK, width=2),
            hovertemplate="<b>%{x}</b><br>fraud rate = %{y:.2%}<extra></extra>",
        ), secondary_y=True)
        fig.update_yaxes(title_text="Fraud rate", secondary_y=True,
                          tickformat=".0%", range=[0, fr_max])
    fig.update_yaxes(title_text="Volume", secondary_y=False)
    fig.update_layout(title="Volume + fraud rate by day-of-week",
                      xaxis_title="Day of week")
    return apply_plotly_theme(fig)


def amount_distribution(today_df: pd.DataFrame) -> go.Figure:
    """Histogram of transaction amount, split by fraud label when present."""
    fig = go.Figure()
    if "is_fraud" in today_df.columns:
        for cls, color, name in [(0, TEAL, "non-fraud"), (1, PINK, "fraud")]:
            sub = today_df[today_df["is_fraud"] == cls]["transaction_amount_corrected"]
            fig.add_trace(go.Histogram(
                x=sub, nbinsx=40, name=name, marker_color=color, opacity=0.6,
                hovertemplate=f"<b>{name}</b><br>amount %{{x}}<br>n = %{{y}}<extra></extra>",
            ))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(
            x=today_df["transaction_amount_corrected"], nbinsx=40, marker_color=PINK))
    fig.update_layout(title="Transaction amount distribution",
                      xaxis_title="Amount", yaxis_title="Count")
    return apply_plotly_theme(fig)


def bivariate_fraud_rate(df: pd.DataFrame, col: str,
                          target: str = "is_fraud") -> go.Figure | str:
    """Per-category fraud rate vs baseline. Returns HTML string when inputs missing."""
    if target not in df.columns or col not in df.columns:
        return f"<p><em>Column {col} or {target} missing - skip.</em></p>"
    grp = (df.groupby(col, dropna=False)
             .agg(n=(target, "size"), fraud_rate=(target, "mean"))
             .reset_index()
             .sort_values("fraud_rate", ascending=False)
             .head(15))
    base = float(df[target].mean())
    grp["gap_pp"] = (grp["fraud_rate"] - base) * 100
    fig = go.Figure(go.Bar(
        x=grp[col].astype(str), y=grp["fraud_rate"],
        marker_color=[PINK if g > 0 else TEAL for g in grp["gap_pp"]],
        customdata=list(zip(grp["n"], grp["gap_pp"])),
        hovertemplate=("<b>%{x}</b><br>fraud rate = %{y:.2%}<br>n = %{customdata[0]:,}"
                       f"<br>gap vs base {base*100:.2f}%: " +
                       "%{customdata[1]:+.2f}pp<extra></extra>"),
    ))
    fig.add_hline(y=base, line_dash="dash", line_color=NAVY,
                  annotation_text=f"base = {base:.2%}", annotation_position="top right")
    fig.update_layout(title=f"Fraud rate by {col}",
                      xaxis_title=col, yaxis_title="Fraud rate")
    fig.update_yaxes(tickformat=".0%")
    return apply_plotly_theme(fig, height=360)


def fraud_rate_segment_grid(today_df: pd.DataFrame) -> go.Figure | str:
    """4-panel grid: fraud rate by category for the most-watched segments."""
    if "is_fraud" not in today_df.columns:
        return "<p><em>Segment grid needs is_fraud labels.</em></p>"
    cols = [c for c in ["transaction_type", "payment_method",
                         "transaction_device", "ua_os"] if c in today_df.columns]
    if not cols:
        return "<p><em>No segment columns available.</em></p>"
    fig = make_subplots(rows=2, cols=2, subplot_titles=cols,
                         vertical_spacing=0.18, horizontal_spacing=0.12)
    base = float(today_df["is_fraud"].mean())
    for i, col in enumerate(cols):
        r, c = (i // 2) + 1, (i % 2) + 1
        grp = (today_df.groupby(col, dropna=False)
                 .agg(n=("is_fraud", "size"), fraud_rate=("is_fraud", "mean"))
                 .reset_index()
                 .sort_values("fraud_rate", ascending=False).head(10))
        gap = (grp["fraud_rate"] - base) * 100
        fig.add_trace(go.Bar(
            x=grp[col].astype(str), y=grp["fraud_rate"],
            marker_color=[PINK if g > 0 else TEAL for g in gap],
            customdata=list(zip(grp["n"], gap)),
            hovertemplate=("<b>%{x}</b><br>fraud rate = %{y:.2%}<br>n = %{customdata[0]:,}"
                           "<br>gap = %{customdata[1]:+.2f}pp<extra></extra>"),
            showlegend=False,
        ), row=r, col=c)
        fig.add_hline(y=base, line_dash="dash", line_color=NAVY, row=r, col=c)
    fig.update_layout(title=f"Fraud rate by segment - baseline = {base:.2%}")
    fig.update_yaxes(tickformat=".0%")
    return apply_plotly_theme(fig, height=520)


# ---------- Tab 1 - diagnostic (statistical significance) -------------------------

CATEGORICAL_FEATURES = [
    "transaction_type", "payment_method", "transaction_device",
    "ua_os", "ua_browser", "ua_is_mobile_or_tablet",
    "merchant_category", "demo_sex", "demo_state", "has_demographics",
    "ip_octet1",
]

NUMERIC_FEATURES = [
    "transaction_amount_corrected", "account_balance_before",
    "account_age", "demo_age",
]


def _cramers_v(observed: np.ndarray) -> float:
    """Cramer's V = sqrt(chi2 / (n * min(k-1, r-1))). Returns 0 on degenerate input."""
    try:
        from scipy.stats import chi2_contingency
    except ImportError:
        return 0.0
    if observed.size == 0 or observed.sum() == 0:
        return 0.0
    chi2, _, _, _ = chi2_contingency(observed, correction=False)
    n = observed.sum()
    k, r = observed.shape
    denom = n * max(min(k - 1, r - 1), 1)
    return float(np.sqrt(chi2 / denom)) if denom else 0.0


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d = (mean_a - mean_b) / pooled_std. Returns 0 on degenerate input."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                     / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled else 0.0


def cramers_v_ranking(df: pd.DataFrame, target: str = "is_fraud") -> "go.Figure | str":
    """Bar chart: Cramer's V per categorical feature vs the target."""
    if target not in df.columns:
        return "<p><em>Cramer's V ranking needs the target column.</em></p>"
    rows = []
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            continue
        ct = pd.crosstab(df[col].fillna("missing"), df[target])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        rows.append({"feature": col, "cramers_v": _cramers_v(ct.values),
                     "n_groups": int(ct.shape[0])})
    if not rows:
        return "<p><em>No categorical features available.</em></p>"
    out = pd.DataFrame(rows).sort_values("cramers_v", ascending=True)
    colors = [PINK if v >= 0.05 else TEAL for v in out["cramers_v"]]
    fig = go.Figure(go.Bar(
        x=out["cramers_v"], y=out["feature"], orientation="h",
        marker_color=colors,
        customdata=out["n_groups"],
        text=[f"{v:.3f}" for v in out["cramers_v"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>V = %{x:.4f}<br>%{customdata} groups<extra></extra>",
    ))
    fig.add_vline(x=0.05, line_dash="dash", line_color=NAVY,
                  annotation_text="V = 0.05 (small effect)",
                  annotation_position="top right", annotation_font_size=10)
    fig.update_layout(
        title="Statistical significance per categorical feature (Cramer's V)",
        xaxis_title="Cramer's V", yaxis_title="Feature")
    return apply_plotly_theme(fig, height=420)


def cohens_d_ranking(df: pd.DataFrame, target: str = "is_fraud") -> "go.Figure | str":
    """Bar chart: |Cohen's d| per numeric feature vs the binary target."""
    if target not in df.columns:
        return "<p><em>Cohen's d ranking needs the target column.</em></p>"
    rows = []
    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            continue
        a = df.loc[df[target] == 1, col].values
        b = df.loc[df[target] == 0, col].values
        d = _cohens_d(a, b)
        rows.append({"feature": col, "cohens_d_abs": abs(d),
                     "direction": "fraud high" if d > 0 else "fraud low"})
    if not rows:
        return "<p><em>No numeric features available.</em></p>"
    out = pd.DataFrame(rows).sort_values("cohens_d_abs", ascending=True)
    colors = [PINK if v >= 0.2 else TEAL for v in out["cohens_d_abs"]]
    fig = go.Figure(go.Bar(
        x=out["cohens_d_abs"], y=out["feature"], orientation="h",
        marker_color=colors,
        customdata=out["direction"],
        text=[f"{v:.3f}" for v in out["cohens_d_abs"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>|d| = %{x:.4f}<br>direction: %{customdata}<extra></extra>",
    ))
    fig.add_vline(x=0.2, line_dash="dash", line_color=NAVY,
                  annotation_text="|d| = 0.2 (small effect)",
                  annotation_position="top right", annotation_font_size=10)
    fig.update_layout(
        title="Statistical separation per numeric feature (|Cohen's d|)",
        xaxis_title="|Cohen's d|", yaxis_title="Feature")
    return apply_plotly_theme(fig, height=320)


def numeric_kpi_strip(today_df: pd.DataFrame) -> dict:
    """Percentile summary used by the descriptive KPI strip in Tab 1."""
    out = {}
    if "transaction_amount_corrected" in today_df.columns:
        s = today_df["transaction_amount_corrected"].dropna()
        out["amount_p50"] = float(s.quantile(0.50))
        out["amount_p95"] = float(s.quantile(0.95))
        out["amount_mean"] = float(s.mean())
    if "account_age" in today_df.columns:
        out["age_mean"] = float(today_df["account_age"].mean())
    if "demo_age" in today_df.columns:
        out["demo_age_mean"] = float(today_df["demo_age"].mean(skipna=True))
    return out


def account_age_distribution(today_df: pd.DataFrame) -> "go.Figure | str":
    """Histogram of account_age split by fraud label."""
    if "account_age" not in today_df.columns:
        return "<p><em>account_age column missing.</em></p>"
    fig = go.Figure()
    if "is_fraud" in today_df.columns:
        for cls, color, name in [(0, TEAL, "non-fraud"), (1, PINK, "fraud")]:
            sub = today_df.loc[today_df["is_fraud"] == cls, "account_age"].dropna()
            if len(sub):
                fig.add_trace(go.Histogram(
                    x=sub, nbinsx=30, name=name, marker_color=color, opacity=0.6))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(
            x=today_df["account_age"].dropna(), nbinsx=30, marker_color=TEAL))
    fig.update_layout(title="Account age distribution",
                      xaxis_title="Account age (days)", yaxis_title="Count")
    return apply_plotly_theme(fig)


def ip_octet1_breakdown(today_df: pd.DataFrame, top_n: int = 12) -> "go.Figure | str":
    """Top ip_octet1 buckets by volume with a fraud-rate overlay."""
    if "ip_octet1" not in today_df.columns or "is_fraud" not in today_df.columns:
        return "<p><em>ip_octet1 or is_fraud missing.</em></p>"
    grp = (today_df.groupby("ip_octet1", dropna=False)
                   .agg(n=("is_fraud", "size"), fraud_rate=("is_fraud", "mean"))
                   .reset_index())
    grp = grp.nlargest(top_n, "n")
    base = float(today_df["is_fraud"].mean())
    gap = (grp["fraud_rate"] - base) * 100
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=grp["ip_octet1"].astype(str), y=grp["n"],
        marker_color=TEAL, opacity=0.7, name="Volume",
        hovertemplate="<b>octet1 = %{x}</b><br>n = %{y:,}<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=grp["ip_octet1"].astype(str), y=grp["fraud_rate"],
        mode="lines+markers",
        line=dict(color=PINK, width=2), name="Fraud rate",
        customdata=gap,
        hovertemplate=("octet1 = %{x}<br>fraud rate = %{y:.2%}<br>"
                       "gap vs base = %{customdata:+.2f}pp<extra></extra>"),
    ), secondary_y=True)
    fig.add_hline(y=base, line_dash="dash", line_color=NAVY,
                  annotation_text=f"base = {base:.2%}",
                  annotation_position="top right", annotation_font_size=10)
    fr_max = max(0.8, float(grp["fraud_rate"].max()) * 1.2)
    fig.update_yaxes(title_text="Volume", secondary_y=False)
    fig.update_yaxes(title_text="Fraud rate", tickformat=".0%",
                     range=[0, fr_max], secondary_y=True)
    fig.update_layout(title=f"IP octet1: top {top_n} buckets by volume",
                      xaxis_title="ip_octet1")
    return apply_plotly_theme(fig)


def demographics_breakdown(today_df: pd.DataFrame,
                            dim: str = "demo_sex") -> "go.Figure | str":
    """Fraud rate per demographic dimension. Returns a caption when missing."""
    if dim not in today_df.columns or "is_fraud" not in today_df.columns:
        return f"<p><em>{dim} or is_fraud missing.</em></p>"
    if today_df[dim].dropna().empty:
        return f"<p><em>All {dim} values are missing on today's batch.</em></p>"
    return bivariate_fraud_rate(today_df, dim)


# ---------- Tab 2 - prediction + evaluation ----------------------------------------

def tier_distribution(pred_df: pd.DataFrame, threshold: float | None = None) -> go.Figure:
    """Tier counts; if ``threshold`` is given, recompute tiers live from proba."""
    df = pred_df.copy()
    if threshold is not None and "y_pred_proba" in df.columns:
        df["tier"] = df["y_pred_proba"].apply(
            lambda p: "high" if p >= 0.7 else ("medium" if p >= 0.5
                       else ("low" if p >= 0.3 else "clear"))
        )
    counts = df["tier"].value_counts().reindex(
        ["clear", "low", "medium", "high"], fill_value=0)
    n_total = int(counts.sum())
    pct = (counts / n_total * 100).round(2) if n_total else counts * 0
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values,
        marker_color=[TIER_COLORS[t] for t in counts.index],
        text=[f"{n:,} ({p}%)" for n, p in zip(counts.values, pct.values)],
        textposition="outside",
        customdata=pct.values,
        hovertemplate="<b>%{x}</b><br>n = %{y:,}<br>%{customdata}%% of batch<extra></extra>",
    ))
    title = "Tier distribution"
    if threshold is not None:
        title += f" - live threshold = {threshold:.2f}"
    fig.update_layout(title=title,
                      xaxis_title="Risk tier", yaxis_title="Number of transactions")
    return apply_plotly_theme(fig)


def proba_histogram(pred_df: pd.DataFrame, threshold: float = 0.25) -> go.Figure:
    """P(fraud) histogram with a v-line at the chosen threshold."""
    fig = go.Figure(go.Histogram(
        x=pred_df["y_pred_proba"], nbinsx=40,
        marker_color=PINK, opacity=0.85,
        hovertemplate="proba range: %{x}<br>count: %{y}<extra></extra>",
    ))
    fig.add_vline(x=threshold, line_dash="dash", line_color=NAVY,
                  annotation_text=f"threshold = {threshold:.2f}",
                  annotation_position="top right")
    fig.update_layout(title="Predicted probability distribution",
                      xaxis_title="P(fraud)", yaxis_title="Count")
    return apply_plotly_theme(fig)


def proba_density_by_class(pred_df: pd.DataFrame) -> go.Figure | str:
    """Density of P(fraud) overlaid by predicted (or true) class."""
    if "y_pred_proba" not in pred_df.columns:
        return "<p><em>y_pred_proba missing.</em></p>"
    fig = go.Figure()
    color_key = "y_true" if "y_true" in pred_df.columns else "y_pred_class"
    if color_key in pred_df.columns:
        for cls, color, name in [(0, TEAL, "non-fraud"), (1, PINK, "fraud")]:
            sub = pred_df[pred_df[color_key] == cls]["y_pred_proba"]
            if len(sub) == 0:
                continue
            fig.add_trace(go.Histogram(
                x=sub, nbinsx=30, name=name, marker_color=color, opacity=0.55,
                histnorm="probability density",
                hovertemplate=f"<b>{name}</b><br>P(fraud) = %{{x:.2f}}<br>"
                              "density = %{y:.3f}<extra></extra>",
            ))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(
            x=pred_df["y_pred_proba"], nbinsx=30, marker_color=PINK, opacity=0.85))
    for thr, label in [(0.30, "clear|low"), (0.50, "low|medium"), (0.70, "medium|high")]:
        fig.add_vline(x=thr, line_dash="dot", line_color=NAVY,
                      annotation_text=label, annotation_position="top",
                      annotation_font_size=9)
    fig.update_layout(title="P(fraud) density - class separation",
                      xaxis_title="P(fraud)", yaxis_title="Density")
    return apply_plotly_theme(fig)


def calibration_curve(pred_df: pd.DataFrame) -> go.Figure | str:
    """Reliability diagram - mean predicted vs observed fraud rate in 10 bins."""
    if "y_pred_proba" not in pred_df.columns or "y_true" not in pred_df.columns:
        return ("<p><em>Calibration needs y_true + y_pred_proba "
                "(only on test backfill, not the daily batch).</em></p>")
    bins = np.linspace(0, 1, 11)
    bin_idx = np.digitize(pred_df["y_pred_proba"], bins) - 1
    bin_idx = np.clip(bin_idx, 0, len(bins) - 2)
    rows = []
    for b in range(len(bins) - 1):
        mask = bin_idx == b
        if mask.sum() < 10:
            continue
        rows.append({
            "bin_mid": (bins[b] + bins[b + 1]) / 2,
            "mean_pred": pred_df["y_pred_proba"][mask].mean(),
            "obs_rate": pred_df["y_true"][mask].mean(),
            "n": int(mask.sum()),
        })
    if not rows:
        return "<p><em>Not enough rows for calibration bins.</em></p>"
    df_cal = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(dash="dash", color="#999"),
        name="Perfect calibration", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=df_cal["mean_pred"], y=df_cal["obs_rate"], mode="lines+markers",
        line=dict(color=PINK, width=2), name="Champion",
        text=[f"n = {n:,}" for n in df_cal["n"]],
        hovertemplate=("mean P(fraud) = %{x:.3f}<br>"
                       "observed rate = %{y:.3f}<br>%{text}<extra></extra>"),
    ))
    fig.update_layout(title="Reliability diagram",
                      xaxis_title="Mean predicted P(fraud)",
                      yaxis_title="Observed fraud rate",
                      xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))
    return apply_plotly_theme(fig)


def threshold_cost_curve(pred_df: pd.DataFrame,
                          c_fn: float = 10.0, c_fp: float = 1.0) -> go.Figure | str:
    """Cost = c_fn*FN + c_fp*FP across thresholds 0.05..0.95."""
    if "y_pred_proba" not in pred_df.columns or "y_true" not in pred_df.columns:
        return "<p><em>Cost curve needs y_true (only on test backfill).</em></p>"
    thresholds = np.arange(0.05, 1.0, 0.05)
    rows = []
    for t in thresholds:
        pred_t = (pred_df["y_pred_proba"] >= t).astype(int)
        fp = int(((pred_t == 1) & (pred_df["y_true"] == 0)).sum())
        fn = int(((pred_t == 0) & (pred_df["y_true"] == 1)).sum())
        rows.append({"threshold": round(float(t), 2),
                      "cost": c_fn * fn + c_fp * fp, "fn": fn, "fp": fp})
    sweep = pd.DataFrame(rows)
    best = sweep.loc[sweep["cost"].idxmin()]
    fig = go.Figure(go.Scatter(
        x=sweep["threshold"], y=sweep["cost"], mode="lines+markers",
        line=dict(color=PINK, width=2), name="Total cost",
        text=[f"FN={r.fn}, FP={r.fp}" for r in sweep.itertuples()],
        hovertemplate="t = %{x}<br>cost = %{y:.0f}<br>%{text}<extra></extra>",
    ))
    fig.add_vline(x=float(best["threshold"]), line_dash="dash", line_color=NAVY,
                  annotation_text=f"cost-optimal = {best['threshold']:.2f}",
                  annotation_position="top right")
    fig.update_layout(
        title=f"Cost curve (C_FN={c_fn:g}, C_FP={c_fp:g}) - sweep over thresholds",
        xaxis_title="Threshold",
        yaxis_title=f"cost = {c_fn:g}·FN + {c_fp:g}·FP")
    return apply_plotly_theme(fig)


def monitor_history(monitor_df: pd.DataFrame | None) -> go.Figure | str:
    """PR-AUC + predicted-vs-observed fraud rate across run dates."""
    if monitor_df is None or len(monitor_df) == 0:
        return ("<p><em>No monitor history yet - run the daily pipeline a few "
                "times to build the trend.</em></p>")
    has_observed = "fraud_rate_observed" in monitor_df.columns
    has_predicted = "fraud_rate_predicted" in monitor_df.columns
    rows = 2 if (has_observed or has_predicted) else 1
    subtitles = ["PR-AUC over runs"]
    if rows == 2:
        subtitles.append("Fraud rate: predicted vs observed")
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                         subplot_titles=subtitles, vertical_spacing=0.18)
    fig.add_trace(go.Scatter(
        x=monitor_df["run_date"], y=monitor_df["pr_auc"],
        mode="lines+markers", line=dict(color=PINK, width=2), name="PR-AUC",
        hovertemplate="%{x}<br>PR-AUC = %{y:.4f}<extra></extra>",
    ), row=1, col=1)
    fig.add_hline(y=0.50, line_dash="dash", line_color=NAVY,
                  annotation_text="baseline 0.50", row=1, col=1)
    if rows == 2:
        if has_predicted:
            fig.add_trace(go.Scatter(
                x=monitor_df["run_date"], y=monitor_df["fraud_rate_predicted"],
                mode="lines+markers", line=dict(color=PINK), name="Predicted",
                hovertemplate="%{x}<br>predicted = %{y:.2%}<extra></extra>",
            ), row=2, col=1)
        if has_observed:
            fig.add_trace(go.Scatter(
                x=monitor_df["run_date"], y=monitor_df["fraud_rate_observed"],
                mode="lines+markers", line=dict(color=TEAL), name="Observed",
                hovertemplate="%{x}<br>observed = %{y:.2%}<extra></extra>",
            ), row=2, col=1)
        fig.update_yaxes(title_text="Fraud rate", tickformat=".0%", row=2, col=1)
    fig.update_yaxes(title_text="PR-AUC", row=1, col=1)
    return apply_plotly_theme(fig, height=600 if rows == 2 else 360)


# ---------- Shared helpers -----------------------------------------------------------

def top_risky_table_rows(pred_df: pd.DataFrame, n: int = 20,
                          tier_filter: list[str] | None = None,
                          min_amount: float = 0.0) -> pd.DataFrame:
    """Sort by P(fraud), keep top-n after optional tier + min-amount filter."""
    cols = [c for c in ["transaction_id", "customer_id", "transaction_timestamp",
                         "transaction_amount_corrected", "y_pred_proba", "tier"]
            if c in pred_df.columns]
    df = pred_df[cols].copy()
    if tier_filter and "tier" in df.columns:
        df = df[df["tier"].isin(tier_filter)]
    if "transaction_amount_corrected" in df.columns:
        df = df[df["transaction_amount_corrected"].fillna(0) >= min_amount]
    if "transaction_timestamp" in df.columns:
        df["transaction_timestamp"] = pd.to_datetime(
            df["transaction_timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
    return df.nlargest(n, "y_pred_proba")
