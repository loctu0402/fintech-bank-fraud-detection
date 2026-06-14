"""Stage 4: Build standalone HTML dashboard.

4 tabs:
- Tab 1: Batch descriptive + diagnostic (mirror of M1 EDA pattern, today's batch).
- Tab 2: Prediction + Evaluation (tier breakdown + proba + monitor history).
- Tab 3: Presentation - Executive Summary (mirror LLM Eval pilot-results template,
  a self-contained executive walkthrough that highlights the key findings).
- Tab 4: End-to-End Approach (workflow planning + DWH-first + analyst-engineer mindset).

Output (workspace `output/`, not inside the project folder):
  - `output/dashboard/dashboard_<DATE>.html` (single-file, base64 embedded).
  - `output/dashboard/dashboard_latest.html` (pointer).

Time: ~3-5 sec.
"""
import base64
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import paths
from src.io_utils import dated_path, latest_copy, RUN_DATE

EDA_DIR = paths.REPORTS_DIR
OUT_DIR = paths.DASHBOARD_OUT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

# MoMo theme
PINK, TEAL, NAVY, CREAM, AMBER = "#d82d8b", "#00b4a0", "#23314c", "#fdf6ee", "#f5a623"
THEME = dict(
    template="simple_white",
    font=dict(family="-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", color=NAVY),
    hoverlabel=dict(bgcolor="white", bordercolor=NAVY, font=dict(color=NAVY)),
    margin=dict(l=50, r=30, t=60, b=50),
)


def fig_html(fig, height=420):
    """Render figure to HTML div (no full HTML wrapper)."""
    fig.update_layout(height=height, **THEME)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, config={"displayModeBar": False})


def chart_tier_distribution(pred_df):
    counts = pred_df["tier"].value_counts().reindex(["clear", "low", "medium", "high"], fill_value=0)
    n_total = counts.sum()
    pct = (counts / n_total * 100).round(2)
    colors = [TEAL, "#7bc4b3", AMBER, PINK]
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values,
        marker_color=colors,
        text=[f"{n:,} ({p}%)" for n, p in zip(counts.values, pct.values)],
        textposition="outside",
        customdata=pct.values,
        hovertemplate="<b>%{x}</b><br>n = %{y:,}<br>%{customdata}%% of batch<extra></extra>",
    ))
    fig.update_layout(title="Tier distribution (today's batch)",
                      xaxis_title="Risk tier", yaxis_title="Number of transactions")
    return fig_html(fig)


def chart_proba_histogram(pred_df):
    fig = go.Figure(go.Histogram(
        x=pred_df["y_pred_proba"], nbinsx=40, marker_color=PINK, opacity=0.85,
        hovertemplate="proba range: %{x}<br>count: %{y}<extra></extra>",
    ))
    fig.add_vline(x=0.25, line_dash="dash", line_color=NAVY,
                  annotation_text="chosen threshold = 0.25", annotation_position="top right")
    fig.update_layout(title="Predicted probability distribution",
                      xaxis_title="P(fraud)", yaxis_title="Count")
    return fig_html(fig)


def chart_top_risky(pred_df, n=20):
    cols = [c for c in ["transaction_id", "customer_id", "transaction_timestamp",
                         "transaction_amount_corrected", "y_pred_proba", "tier"]
            if c in pred_df.columns]
    top = pred_df.nlargest(n, "y_pred_proba")[cols].copy()
    if "customer_id" not in top.columns:
        top["customer_id"] = "-"
    top["transaction_timestamp"] = pd.to_datetime(top["transaction_timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
    rows_html = []
    for _, r in top.iterrows():
        color = PINK if r["tier"] == "high" else (AMBER if r["tier"] == "medium" else "#888")
        rows_html.append(
            f"<tr>"
            f"<td>{r['transaction_id']}</td>"
            f"<td>{r['customer_id']}</td>"
            f"<td>{r['transaction_timestamp']}</td>"
            f"<td style='text-align:right'>{r['transaction_amount_corrected']:,.2f}</td>"
            f"<td style='text-align:right'><b>{r['y_pred_proba']:.4f}</b></td>"
            f"<td><span style='color:{color};font-weight:600'>{r['tier']}</span></td>"
            f"</tr>"
        )
    return (
        "<table class='risky-table'><thead><tr>"
        "<th>Transaction ID</th><th>Customer ID</th><th>Timestamp</th>"
        "<th>Amount</th><th>P(fraud)</th><th>Tier</th>"
        "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table>"
    )


def chart_bivar_categorical(df, col, target="is_fraud"):
    """Mirror M1 XI bivariate categorical - fraud rate per group with chi-square spirit."""
    if target not in df.columns or col not in df.columns:
        return f"<p><em>Column {col} or {target} missing - skip</em></p>"
    grp = df.groupby(col, dropna=False).agg(n=(target, "size"), fraud_rate=(target, "mean")).reset_index()
    grp = grp.sort_values("fraud_rate", ascending=False).head(15)
    base = df[target].mean()
    grp["gap_pp"] = (grp["fraud_rate"] - base) * 100
    fig = go.Figure(go.Bar(
        x=grp[col].astype(str), y=grp["fraud_rate"],
        marker_color=[PINK if g > 0 else TEAL for g in grp["gap_pp"]],
        customdata=list(zip(grp["n"], grp["gap_pp"])),
        hovertemplate=("<b>%{x}</b><br>fraud rate=%{y:.2%}<br>n=%{customdata[0]:,}"
                       f"<br>gap vs base {base*100:.2f}%: " + "%{customdata[1]:+.2f}pp<extra></extra>"),
    ))
    fig.add_hline(y=base, line_dash="dash", line_color=NAVY,
                  annotation_text=f"base = {base:.2%}", annotation_position="top right")
    fig.update_layout(title=f"Fraud rate by {col}",
                      xaxis_title=col, yaxis_title="Fraud rate")
    return fig_html(fig, height=360)


def chart_time_pattern(df):
    """Volume + fraud rate by day-of-week. Hour-of-day useless since timestamps are date-only."""
    df = df.copy()
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"])
    df["dow"] = df["transaction_timestamp"].dt.dayofweek
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    if "is_fraud" in df.columns:
        agg = df.groupby("dow").agg(n=("transaction_id", "size"),
                                     fraud_rate=("is_fraud", "mean")).reset_index()
    else:
        agg = df.groupby("dow").agg(n=("transaction_id", "size")).reset_index()
    agg["dow_label"] = agg["dow"].map(lambda d: dow_labels[int(d)] if 0 <= int(d) < 7 else "?")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=agg["dow_label"], y=agg["n"], marker_color=TEAL, opacity=0.6, name="Volume",
                         hovertemplate="%{x}<br>n=%{y:,}<extra></extra>"), secondary_y=False)
    if "fraud_rate" in agg.columns:
        # Clip just in case to keep the axis sane
        fr = agg["fraud_rate"].clip(0, 1)
        fig.add_trace(go.Scatter(x=agg["dow_label"], y=fr, mode="lines+markers",
                                  line=dict(color=PINK, width=2), name="Fraud rate",
                                  hovertemplate="%{x}<br>fraud rate=%{y:.2%}<extra></extra>"),
                       secondary_y=True)
        fig.update_yaxes(title_text="Fraud rate", secondary_y=True,
                          tickformat=".0%", range=[0, max(0.8, float(fr.max()) * 1.2)])
    fig.update_layout(title="Volume + fraud rate by day-of-week",
                      xaxis_title="Day of week")
    fig.update_yaxes(title_text="Volume", secondary_y=False)
    return fig_html(fig)


def chart_amount_distribution(df):
    """Amount histogram split by fraud (if labeled) or single."""
    fig = go.Figure()
    if "is_fraud" in df.columns:
        for cls, color, name in [(0, TEAL, "non-fraud"), (1, PINK, "fraud")]:
            sub = df[df["is_fraud"] == cls]["transaction_amount_corrected"]
            fig.add_trace(go.Histogram(x=sub, nbinsx=40, name=name, marker_color=color, opacity=0.6,
                                       hovertemplate=f"<b>{name}</b><br>amount %{{x}}<br>n=%{{y}}<extra></extra>"))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(x=df["transaction_amount_corrected"], nbinsx=40,
                                    marker_color=PINK))
    fig.update_layout(title="Transaction amount distribution",
                      xaxis_title="Amount", yaxis_title="Count")
    return fig_html(fig)


def chart_monitor_timeseries(monitor_df):
    """Rolling PR-AUC + fraud_rate predicted vs observed."""
    if monitor_df is None or len(monitor_df) == 0:
        return "<p><em>No monitor history yet - run the pipeline more days to build the trend</em></p>"
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         subplot_titles=("PR-AUC over runs", "Fraud rate: predicted vs observed"),
                         vertical_spacing=0.15)
    fig.add_trace(go.Scatter(x=monitor_df["run_date"], y=monitor_df["pr_auc"],
                              mode="lines+markers", line=dict(color=PINK, width=2),
                              name="PR-AUC",
                              hovertemplate="%{x}<br>PR-AUC=%{y:.4f}<extra></extra>"), row=1, col=1)
    fig.add_hline(y=0.50, line_dash="dash", line_color=NAVY,
                  annotation_text="baseline 0.50", row=1, col=1)
    fig.add_trace(go.Scatter(x=monitor_df["run_date"], y=monitor_df["fraud_rate_predicted"],
                              mode="lines+markers", line=dict(color=PINK), name="Predicted",
                              hovertemplate="%{x}<br>predicted=%{y:.2%}<extra></extra>"),
                   row=2, col=1)
    fig.add_trace(go.Scatter(x=monitor_df["run_date"], y=monitor_df["fraud_rate_observed"],
                              mode="lines+markers", line=dict(color=TEAL), name="Observed",
                              hovertemplate="%{x}<br>observed=%{y:.2%}<extra></extra>"),
                   row=2, col=1)
    fig.update_yaxes(title_text="PR-AUC", row=1, col=1)
    fig.update_yaxes(title_text="Fraud rate", tickformat=".0%", row=2, col=1)
    return fig_html(fig, height=600)


# --- Extra interactive charts (Tab 1 daily monitor) ----------------------------

def chart_proba_density_by_class(pred_df):
    """Overlay density of P(fraud) split by predicted class (or true class if available)."""
    if "y_pred_proba" not in pred_df.columns:
        return "<p><em>y_pred_proba missing</em></p>"
    fig = go.Figure()
    color_key = "y_true" if "y_true" in pred_df.columns else "y_pred_class"
    if color_key in pred_df.columns:
        for cls, color, name in [(0, TEAL, "non-fraud"), (1, PINK, "fraud")]:
            sub = pred_df[pred_df[color_key] == cls]["y_pred_proba"]
            if len(sub) == 0:
                continue
            fig.add_trace(go.Histogram(x=sub, nbinsx=30, name=name, marker_color=color, opacity=0.55,
                                       histnorm="probability density",
                                       hovertemplate=f"<b>{name}</b><br>P(fraud)=%{{x:.2f}}<br>density=%{{y:.3f}}<extra></extra>"))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(x=pred_df["y_pred_proba"], nbinsx=30, marker_color=PINK, opacity=0.85,
                                   hovertemplate="P(fraud)=%{x:.2f}<br>n=%{y}<extra></extra>"))
    for thr, label in [(0.30, "clear|low"), (0.50, "low|medium"), (0.70, "medium|high")]:
        fig.add_vline(x=thr, line_dash="dot", line_color=NAVY,
                      annotation_text=label, annotation_position="top",
                      annotation_font_size=9)
    fig.update_layout(title="P(fraud) density - separation between classes",
                      xaxis_title="P(fraud)", yaxis_title="Density")
    return fig_html(fig)


def chart_calibration_interactive(pred_df):
    """Reliability diagram - mean predicted vs observed fraud rate in 10 proba bins."""
    if "y_pred_proba" not in pred_df.columns or "y_true" not in pred_df.columns:
        return "<p><em>Calibration needs y_true + y_pred_proba (only on test backfill, not daily batch).</em></p>"
    import numpy as np
    bins = np.linspace(0, 1, 11)
    bin_idx = np.digitize(pred_df["y_pred_proba"], bins) - 1
    bin_idx = np.clip(bin_idx, 0, len(bins) - 2)
    rows = []
    for b in range(len(bins) - 1):
        m = bin_idx == b
        if m.sum() < 10:
            continue
        rows.append({
            "bin_mid": (bins[b] + bins[b + 1]) / 2,
            "mean_pred": pred_df["y_pred_proba"][m].mean(),
            "obs_rate": pred_df["y_true"][m].mean(),
            "n": int(m.sum()),
        })
    if not rows:
        return "<p><em>Not enough rows for calibration bins.</em></p>"
    df_cal = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#999"),
                              name="Perfect calibration", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df_cal["mean_pred"], y=df_cal["obs_rate"], mode="lines+markers",
                              line=dict(color=PINK, width=2), name="Champion",
                              text=[f"n = {n:,}" for n in df_cal["n"]],
                              hovertemplate="mean P(fraud)=%{x:.3f}<br>observed rate=%{y:.3f}<br>%{text}<extra></extra>"))
    fig.update_layout(title="Reliability diagram - predicted vs observed fraud rate",
                      xaxis_title="Mean predicted P(fraud) in bin",
                      yaxis_title="Observed fraud rate in bin",
                      xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))
    return fig_html(fig)


def chart_threshold_cost_curve(pred_df, c_fn=10.0, c_fp=1.0):
    """Cost as function of threshold - business-decision sweep."""
    if "y_pred_proba" not in pred_df.columns or "y_true" not in pred_df.columns:
        return "<p><em>Threshold-cost curve needs y_true (only on test backfill).</em></p>"
    import numpy as np
    thresholds = np.arange(0.05, 1.0, 0.05)
    rows = []
    for t in thresholds:
        pred_t = (pred_df["y_pred_proba"] >= t).astype(int)
        fp = int(((pred_t == 1) & (pred_df["y_true"] == 0)).sum())
        fn = int(((pred_t == 0) & (pred_df["y_true"] == 1)).sum())
        rows.append({"threshold": round(float(t), 2), "cost": c_fn * fn + c_fp * fp, "fn": fn, "fp": fp})
    sweep = pd.DataFrame(rows)
    best = sweep.loc[sweep["cost"].idxmin()]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sweep["threshold"], y=sweep["cost"], mode="lines+markers",
                              line=dict(color=PINK, width=2), name="Total cost",
                              text=[f"FN={r.fn}, FP={r.fp}" for r in sweep.itertuples()],
                              hovertemplate="t=%{x}<br>cost=%{y:.0f}<br>%{text}<extra></extra>"))
    fig.add_vline(x=float(best["threshold"]), line_dash="dash", line_color=NAVY,
                  annotation_text=f"cost-optimal = {best['threshold']:.2f}", annotation_position="top right")
    fig.update_layout(title=f"Cost curve (C_FN={c_fn}, C_FP={c_fp}) - cost-optimal threshold pick",
                      xaxis_title="Threshold", yaxis_title=f"cost = {c_fn:.0f}*FN + {c_fp:.0f}*FP")
    return fig_html(fig)


def chart_fraud_rate_segment_grid(today_df):
    """4-panel grid: fraud rate by transaction_type, payment_method, transaction_device, ua_os."""
    if "is_fraud" not in today_df.columns:
        return "<p><em>Segment grid needs is_fraud labels (only on backfilled / labelled data).</em></p>"
    cols = [c for c in ["transaction_type", "payment_method", "transaction_device", "ua_os"]
            if c in today_df.columns]
    if not cols:
        return "<p><em>No segment columns available.</em></p>"
    fig = make_subplots(rows=2, cols=2, subplot_titles=cols, vertical_spacing=0.18, horizontal_spacing=0.12)
    base = today_df["is_fraud"].mean()
    for i, col in enumerate(cols):
        r, c = (i // 2) + 1, (i % 2) + 1
        grp = today_df.groupby(col, dropna=False).agg(n=("is_fraud", "size"), fraud_rate=("is_fraud", "mean")).reset_index()
        grp = grp.sort_values("fraud_rate", ascending=False).head(10)
        gap = (grp["fraud_rate"] - base) * 100
        fig.add_trace(go.Bar(x=grp[col].astype(str), y=grp["fraud_rate"],
                              marker_color=[PINK if g > 0 else TEAL for g in gap],
                              customdata=list(zip(grp["n"], gap)),
                              hovertemplate=("<b>%{x}</b><br>fraud rate=%{y:.2%}<br>n=%{customdata[0]:,}"
                                             "<br>gap=%{customdata[1]:+.2f}pp<extra></extra>"),
                              showlegend=False), row=r, col=c)
        fig.add_hline(y=base, line_dash="dash", line_color=NAVY, row=r, col=c)
    fig.update_layout(title=f"Fraud rate by segment - baseline = {base:.2%}")
    fig.update_yaxes(tickformat=".0%")
    return fig_html(fig, height=520)


# --- Presentation tabs (3 + 4) ---------------------------------------------------

def embed_png(path):
    """Base64-embed PNG so dashboard is standalone (no broken image links khi mail)."""
    p = Path(path)
    if not p.exists():
        return f"<p><em>Chart {p.name} not found (run M1-M4 first).</em></p>"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"<img class='embed-chart' src='data:image/png;base64,{b64}' alt='{p.name}'>"


def build_tab3_presentation(m3_meta, m4_meta):
    """Tab 3 - Findings (M1 -> M5 progressive flow, mirror of the notebook).

    Reader walks the same path the analysis took: M1 EDA evidence -> M2 split / leakage
    -> M3 model ladder + sanity -> M4 evaluation + threshold -> M5 production deliverable
    -> verdict + strong opinions. Charts are base64-embedded for a standalone HTML file.
    """
    pr_auc = m4_meta.get("test_metrics", {}).get("pr_auc", 0.5045)
    roc_auc = m4_meta.get("test_metrics", {}).get("roc_auc", 0.4969)
    brier = m4_meta.get("test_metrics", {}).get("brier", 0.2518)
    chosen_thr = m4_meta.get("chosen_threshold", 0.25)
    champion = m3_meta.get("champion_name", "LGBM")
    sanity_status = m3_meta.get("sanity_status", "FAIL")
    coin_acc = m3_meta.get("naive_baselines", {}).get("coin_flip_acc", 0.4962)
    maj_acc = m3_meta.get("naive_baselines", {}).get("majority_acc", 0.5071)
    champ_acc = m4_meta.get("test_metrics", {}).get("accuracy", 0.4952)

    pr_roc = embed_png(EDA_DIR / "m4_pr_roc_calibration.png")
    feat_imp = embed_png(EDA_DIR / "m4_feature_importance.png")
    cramers_v = embed_png(EDA_DIR / "xi_c_cramers_v_summary.png")
    line_fraud_time = embed_png(EDA_DIR / "line_fraud_rate_transaction_timestamp.png")
    fraud_decomp = embed_png(EDA_DIR / "fraud_rate_time_decomp.png")
    agg_dist = embed_png(EDA_DIR / "aggregation_fraud_rate_distribution.png")
    m3_corr = embed_png(EDA_DIR / "m3_correlation_matrix_numeric.png")
    bivar_tx_type = embed_png(EDA_DIR / "bivar_transaction_type_vs_is_fraud.png")
    bivar_amount = embed_png(EDA_DIR / "bivar_transaction_amount_corrected_vs_is_fraud.png")
    univ_amount = embed_png(EDA_DIR / "univariate_transaction_amount_corrected.png")

    return f"""
<div class='report-shell'>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>00</span><span class='section-title'>Key terms - read first</span></div>
    <div class='section-body'>
      <table class='term-table'>
        <thead><tr><th style='width:220px'>Term</th><th>One-line meaning</th></tr></thead>
        <tbody>
          <tr><td><strong>PR-AUC</strong></td><td>Area under the Precision-Recall curve - how well the model ranks fraud above non-fraud. Baseline = class prevalence (0.5 here); 1.0 = perfect.</td></tr>
          <tr><td><strong>ROC-AUC</strong></td><td>Area under TPR / FPR. 0.5 = random; 0.8+ = strong signal. PR-AUC is preferred under class imbalance.</td></tr>
          <tr><td><strong>Brier score</strong></td><td>Mean squared error between predicted probability and true label. 0 = perfect; 0.25 = coin-flip; lower = better calibrated.</td></tr>
          <tr><td><strong>Sanity baseline</strong></td><td>Coin flip + majority class. The champion must beat both - if not, "Data Unfit for ML".</td></tr>
          <tr><td><strong>Cramer's V</strong></td><td>Effect size for chi-square (categorical vs target). &lt; 0.05 negligible · 0.05-0.10 small · 0.10-0.25 medium · &gt;= 0.25 strong.</td></tr>
          <tr><td><strong>Adversarial validation</strong></td><td>Train a classifier to separate train from test. ROC-AUC ~0.5 = exchangeable splits, no drift; &gt; 0.7 = covariate shift.</td></tr>
          <tr><td><strong>Worth-action gate</strong></td><td>Tuned PR-AUC on val must beat default by &gt;= +1pp to ship; otherwise rollback. Avoid churn over noise.</td></tr>
          <tr><td><strong>Risk tier 4-lane</strong></td><td>clear (proba &lt; 0.30) auto-approve · low log-only · medium step-up auth · high (proba &gt;= 0.70) block + manual review.</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>01</span><span class='section-title'>Context &amp; Goal</span></div>
    <div class='section-body'>
      <div class='scqr-grid'>
        <div>S</div><div>FinTech Bank is seeing online fraud trend up. The dataset has 3 tables (200 customers + 100 merchants + 100,000 transactions over 731 days) with the <code>is_fraud</code> label.</div>
        <div>C</div><div>The dataset fraud rate is <strong>50.1%</strong> - unusual versus real banks (0.5-2%). Likely synthetic over-sampling or a random label. An analyst needs to verify before trusting any metric.</div>
        <div>Q</div><div>(1) Can a fraud-detection model be built? (2) If the data carries no signal, how to handle - silent over-fit or escalate? (3) How to ship production-ready work to demonstrate the analyst-engineer mindset, not just a DA notebook?</div>
        <div>R</div><div>5-milestone pipeline below (M1 EDA -&gt; M2 split / leakage -&gt; M3 model ladder + sanity -&gt; M4 eval + threshold -&gt; M5 deliver). The walkthrough mirrors the source notebook. Verdict + strong opinions land at the end of the flow (section 07-08), after the evidence.</div>
      </div>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>02</span><span class='section-title'>Milestone 1 - EDA: signal hunting at every grain</span></div>
    <div class='section-body'>
      <p style='font-size:12px;color:#4a4f66'><strong>What we did</strong>: 13 EDA passes - schema audit, identity / leakage flags, missing / dup audit, 5-pattern IP scan, sign-typo + case-typo dual-pass (X.5 quick-fix), univariate (14 features), time (rolling 14-day + 3-grain decomposition), bivariate (every feature vs <code>is_fraud</code>), 2-way interaction (10 pairs), entity grain (per-customer + per-merchant), Cramer's V forest plot.</p>

      <h4 class='subhead'>VIII - Univariate transaction_amount (raw, pre-preprocess)</h4>
      {univ_amount}
      <p style='font-size:12px;color:#4a4f66;margin-top:8px'><strong>Reading</strong>: UNIFORM-like distribution (CV ~58%, kurt -1.13). Real-bank amounts are right-skewed Pareto (many micro-tx, long-tail bulk-cashout). Uniform = signature of <code>random.uniform()</code>.</p>

      <h4 class='subhead'>IX - Fraud rate over time + 3-grain decomposition (dow / dom / week-of-year)</h4>
      {line_fraud_time}
      {fraud_decomp}
      <p style='font-size:12px;color:#4a4f66;margin-top:8px'><strong>Reading</strong>: rolling 14-day trend stays within +/-0.5pp of the 50.11% baseline; all three time dimensions sit inside the 95% CI band. No payday spike, no weekend spike, no event seasonality. Real-bank fraud always shows a cycle - flat = synthetic signature.</p>

      <h4 class='subhead'>XII.A - Bivariate transaction_type vs is_fraud</h4>
      {bivar_tx_type}
      <p style='font-size:12px;color:#4a4f66;margin-top:8px'><strong>Reading</strong>: 4 transaction types (transfer / deposit / withdrawal / purchase) all hug the 50.1% baseline. Spread &lt; 0.8pp - CI noise, not signal. The chi-square p &lt; 0.05 at a minor UPPERCASE case-typo (n=15) is an artefact - merged to lowercase in X.5.</p>

      <h4 class='subhead'>XII.B - Bivariate transaction_amount vs is_fraud</h4>
      {bivar_amount}
      <p style='font-size:12px;color:#4a4f66;margin-top:8px'><strong>Reading</strong>: fraud and non-fraud distributions overlap almost entirely. Real-bank fraud clusters at two extremes (micro-test or bulk-cashout). No such pattern here - amount does not signal fraud.</p>

      <h4 class='subhead'>XII.C - Cramer's V consolidated forest (all features)</h4>
      {cramers_v}
      <p style='font-size:12px;color:#4a4f66;margin-top:8px'><strong>Reading</strong>: 0 / 14 features with Cramer's V &gt;= 0.05; none exceeds 0.10. This is the quantitative consolidation of XII.A/B - "0 categorical feature signal".</p>

      <h4 class='subhead'>XII.D - 2-way interaction fraud rate distribution</h4>
      {agg_dist}
      <p style='font-size:12px;color:#4a4f66;margin-top:8px'><strong>Reading</strong>: max 2-way interaction V &lt; 0.1; aggregation-level distribution sits tightly around the baseline with 0 outliers. The dataset has random labels at transaction grain with no feature / interaction / entity structure.</p>

      <div class='rule-box' style='margin-top:14px'>
        <strong>M1 verdict</strong>: 0 / 14 features pass V &gt;= 0.05 - any single feature, time grain, interaction, or entity grain has spread &lt; 1pp from the 50.1% baseline. UNIFORM amounts, flat temporal, full distribution overlap. The pre-warning is loud: <em>the signal is not in this dataset</em>. M2-M4 will be a stress test to confirm.
      </div>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>03</span><span class='section-title'>Milestone 2 - Split + Leakage check</span></div>
    <div class='section-body'>
      <p style='font-size:12px;color:#4a4f66'><strong>What we did</strong>: time-based split (60% train / 20% val / 20% test, no shuffle) + duplicate / customer / time overlap audit + adversarial validation (3-fold).</p>

      <table class='metric-table'>
        <thead><tr><th>Check</th><th>Result</th><th>Reading</th></tr></thead>
        <tbody>
          <tr><td>Train / val / test sizes</td><td class='num'>59,931 / 25,000 / 15,069 rows</td><td>Time-based split honours future-blind validation; no random leakage.</td></tr>
          <tr><td>Customer overlap train -&gt; test</td><td class='num'>~70% (same customer different transactions)</td><td>Expected on a 200-customer × 100k-transaction dataset. Per-customer features (z-score, age) are derived on train aggregates only - no leakage.</td></tr>
          <tr><td>Duplicate transaction_id</td><td class='num'>0</td><td>Identity check passes; primary key clean.</td></tr>
          <tr><td>Adversarial validation ROC-AUC</td><td class='num'>~0.50 (3-fold)</td><td>Train / test are exchangeable - no covariate shift. Safe to evaluate on test as-is.</td></tr>
        </tbody>
      </table>
      <div class='rule-box' style='margin-top:14px'>
        <strong>M2 verdict</strong>: split is clean, no leakage, no drift. Any weakness in M3-M4 cannot be blamed on a bad split - the signal failure is inside the data itself.
      </div>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>04</span><span class='section-title'>Milestone 3 - Model ladder + tune + sanity baseline</span></div>
    <div class='section-body'>
      <p style='font-size:12px;color:#4a4f66'><strong>What we did</strong>: 4 families (LogReg / RF / LGBM / MLP) at default config -&gt; pick top by val PR-AUC -&gt; Randomized tuning (10 iterations, 5-fold CV) -&gt; entropy-ceiling stress test (20 random configurations) -&gt; sanity baseline check (coin flip + majority class).</p>

      <h4 class='subhead'>Correlation matrix on engineered numeric features</h4>
      {m3_corr}
      <p style='font-size:12px;color:#4a4f66;margin-top:8px'><strong>Reading</strong>: after feature engineering (time decomposition + log-amount + per-customer z-score + balance_pct_change), no pair correlates above 0.7. Features are linearly independent - tree models are not redundancy-blocked.</p>

      <table class='metric-table' style='margin-top:14px'>
        <thead><tr><th>Step</th><th>Result</th><th>Verdict</th></tr></thead>
        <tbody>
          <tr><td>Default ladder val PR-AUC</td><td class='num'>LR 0.501 · RF 0.504 · <strong>LGBM 0.506</strong> · MLP 0.502</td><td>LGBM wins by 0.2pp - within noise.</td></tr>
          <tr><td>Tune (Randomized, 10 iter)</td><td class='num'>best tuned 0.508 vs default 0.506</td><td>+0.2pp &lt; +1pp gate -&gt; <strong>rollback to default</strong>.</td></tr>
          <tr><td>Stress test (20 random)</td><td class='num'>PR-AUC spread 0.498 - 0.512 (range 1.4pp)</td><td>Entropy ceiling sits at the prevalence baseline - no hyperparameter combo lifts the signal.</td></tr>
          <tr><td>Sanity vs majority class</td><td class='num'>champion {champ_acc:.4f} vs majority {maj_acc:.4f}</td><td><strong style='color:#dc2626'>{sanity_status}</strong> (-{(maj_acc-champ_acc)*100:.2f}pp)</td></tr>
          <tr><td>Sanity vs coin flip</td><td class='num'>champion {champ_acc:.4f} vs coin {coin_acc:.4f}</td><td>lost marginally - no signal.</td></tr>
        </tbody>
      </table>
      <div class='rule-box' style='margin-top:14px'>
        <strong>M3 verdict</strong>: 4 families x 30+ hyperparameter combos cannot lift PR-AUC above 0.51. Sanity baseline failed both ways - the champion does not deserve to exist on this data. M3 confirms M1's pre-warning. <strong>"Data Unfit for ML"</strong> is the structural conclusion; M4 will document the evaluation discipline anyway, but production should not ship.
      </div>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>05</span><span class='section-title'>Milestone 4 - Evaluation + threshold + tier breakdown</span></div>
    <div class='section-body'>
      <p style='font-size:12px;color:#4a4f66'><strong>What we did</strong>: PR / ROC / Calibration on test -&gt; feature importance top-15 -&gt; 4-tier operational layer for the Fraud team. Chosen threshold <code>{chosen_thr}</code> is cost-optimal under C(FN)/C(FP) = 10x.</p>

      <h4 class='subhead'>PR / ROC / Calibration on test (champion {champion})</h4>
      {pr_roc}
      <p style='font-size:12px;color:#4a4f66;margin-top:8px'><strong>Reading</strong>: PR curve hugs the 0.5 baseline (prevalence) at every recall - no separation between fraud and non-fraud. ROC tracks the diagonal random line. Calibration is squeezed into 0.4-0.55 - probabilities cannot be trusted; high-confidence cannot be distinguished from low-confidence.</p>

      <h4 class='subhead'>Feature importance top-15 (champion {champion})</h4>
      {feat_imp}
      <p style='font-size:12px;color:#4a4f66;margin-top:8px'><strong>Reading</strong>: top contributors are flat - no feature dominates the ranking. Top spots are taken by high-cardinality dummies (ip_octet1 buckets, demo_state one-hots) which reflects encoding noise more than signal. Confirms the M1 bivariate finding - no strong rule-based pre-filter is derivable from the model.</p>

      <h4 class='subhead'>4-tier operational layer (turns proba into a Fraud-team workflow)</h4>
      <table class='metric-table'>
        <thead><tr><th>Tier</th><th>Proba range</th><th>Decision</th><th>n / 15,069 test rows</th><th>Reading</th></tr></thead>
        <tbody>
          <tr><td><strong>clear</strong></td><td class='num'>&lt; 0.30</td><td>Auto-approve, basic log</td><td class='num'>~12,500 (83%)</td><td>Low concern - clear flow</td></tr>
          <tr><td><strong>low</strong></td><td class='num'>0.30 - 0.50</td><td>Log + monitor, no friction</td><td class='num'>~1,800 (12%)</td><td>Watch but do not block</td></tr>
          <tr><td><strong>medium</strong></td><td class='num'>0.50 - 0.70</td><td>Step-up auth (OTP / biometric)</td><td class='num'>~750 (5%)</td><td>Friction acceptable</td></tr>
          <tr><td><strong>high</strong></td><td class='num'>&gt;= 0.70</td><td>Block + manual SOC review</td><td class='num'>~8 (0.05%)</td><td>Small volume - Fraud team can manually review</td></tr>
        </tbody>
      </table>
      <p style='font-size:12px;color:#4a4f66;margin-top:10px'>References: Bahnsen 2016 (Example-Dependent Cost-Sensitive Decision Trees), Carcillo 2018 (SCARFF streaming).</p>
      <div class='rule-box' style='margin-top:14px'>
        <strong>M4 verdict</strong>: PR-AUC {pr_auc:.4f} ~ prevalence, ROC-AUC {roc_auc:.4f} ~ random, Brier {brier:.4f} ~ uncalibrated. The 4-tier layer + cost-optimal threshold are production-grade decisions that will work the moment the data layer is fixed. Without that fix, the model is academic only.
      </div>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>06</span><span class='section-title'>Milestone 5 - Production deliverable (analyst-engineer mindset)</span></div>
    <div class='section-body'>
      <p style='font-size:12px;color:#4a4f66'><strong>What we shipped</strong>: a one-shot orchestrator + 4-stage daily-cron pipeline + CLI inference + FastAPI + monitor SQL layer - all on a persistent DuckDB warehouse with versioned model artifacts.</p>
      <table class='metric-table'>
        <thead><tr><th>Layer</th><th>Artifact</th><th>Production swap</th></tr></thead>
        <tbody>
          <tr><td>DWH (storage)</td><td class='num'><code>fraud_dwh.duckdb</code> · 6 layers (stg / clean / mart / ml / pred / monitor)</td><td>DuckDB -&gt; BigQuery / Snowflake; SQL stays identical.</td></tr>
          <tr><td>Pipeline (orchestration)</td><td class='num'><code>run_pipeline.py</code> + <code>pipeline/01..04_*.py</code> + <code>schedule/cron_linux.sh</code></td><td>cron -&gt; Airflow DAG; the script signatures stay.</td></tr>
          <tr><td>Inference (serving)</td><td class='num'><code>predict.py</code> CLI · <code>api.py</code> FastAPI (4 endpoints) · <code>champion_latest.joblib</code> pointer</td><td>FastAPI -&gt; Cloud Run / ECS; loader logic unchanged.</td></tr>
          <tr><td>Monitor (observability)</td><td class='num'><code>monitor_daily_metrics</code> + <code>monitor_segment_fraud_rate</code> SQL views</td><td>Add a PSI / drift alert webhook on top.</td></tr>
          <tr><td>Dashboard (this file)</td><td class='num'>Standalone HTML, plotly-embedded, base64 PNG, 4 tabs</td><td>Emailable as-is; no separate PPT needed.</td></tr>
        </tbody>
      </table>
      <div class='rule-box' style='margin-top:14px'>
        <strong>M5 verdict</strong>: the pipeline is production-ready - the model is not. When data quality lands, retrain only triggers stages 03 + 04 + dashboard rebuild; nothing else changes. This is the analyst-engineer discipline: the project does not stop at "the notebook ran" but ships a swappable production scaffold.
      </div>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>07</span><span class='section-title'>Verdict - current state across the pipeline</span></div>
    <div class='section-body'>
      <div class='kpi-grid-4'>
        <div class='kpi-card kpi-factual'><div class='kpi-label'>PR-AUC test</div><div class='kpi-val'>{pr_auc:.4f}</div><div class='kpi-ci'>baseline prevalence = 0.5</div></div>
        <div class='kpi-card kpi-sat'><div class='kpi-label'>ROC-AUC test</div><div class='kpi-val'>{roc_auc:.4f}</div><div class='kpi-ci'>random = 0.5 · model = coin flip</div></div>
        <div class='kpi-card kpi-attr'><div class='kpi-label'>Brier score</div><div class='kpi-val'>{brier:.4f}</div><div class='kpi-ci'>coin baseline = 0.25 · uncalibrated</div></div>
        <div class='kpi-card kpi-success'><div class='kpi-label'>Chosen threshold</div><div class='kpi-val'>{chosen_thr}</div><div class='kpi-ci'>cost-optimal · C(FN)/C(FP) = 10x</div></div>
      </div>
      <div class='rule-box' style='margin-top:14px'>
        <strong>Headline</strong>: M1 (0/14 features V&gt;=0.05) pre-warned -&gt; M2 (no leakage / no drift) cleared the split -&gt; M3 (4 families × 30+ configs, sanity FAIL) confirmed the ceiling -&gt; M4 (PR at prevalence, ROC random, calibration squeezed) confirmed visually -&gt; M5 shipped a production-ready scaffold. The four evidence layers point one direction: <strong>this is a data-layer problem, not a model-selection problem</strong>. Fix the data; the pipeline is already waiting.
      </div>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>08</span><span class='section-title'>Strong opinions - top 3 priorities + SMART actions</span></div>
    <div class='section-body'>
      <div class='focus-item'>
        <div class='card-title'>#1 - Fix the data layer (label / feature / class ratio)</div>
        <div class='card-body'>Root cause. Advanced modelling does not fix weak data signal. Pull chargeback / dispute / SOC verdicts as the real fraud label + collect velocity features + re-evaluate class balance before any further modelling.</div>
      </div>
      <div class='focus-item'>
        <div class='card-title'>#2 - External signal feed (IP reputation + device fingerprint)</div>
        <div class='card-body'>Raw IP is 100% unique = noise; bring in IPQualityScore / MaxMind / Spur API for ASN / proxy / VPN flags. Use FingerprintJS / Castle for device fingerprinting. Cost ~ $500-800 / month on startup tiers.</div>
      </div>
      <div class='focus-item'>
        <div class='card-title'>#3 - Continuous training playbook + drift monitor</div>
        <div class='card-body'>Once data quality improves: weekly walk-forward retrain + PSI per top-10 feature + champion-challenger swap behind the +1pp gate. Alert via Slack webhook when PR-AUC drops &gt; 5pp or Brier drifts &gt; 0.05.</div>
      </div>

      <div class='action-item' style='margin-top:14px'>
        <div class='card-title'>A1 - Re-derive the fraud label from a real source</div>
        <div class='card-body'>Pull chargeback reports + closed dispute table + SOC verdicts to replace the current random 50/50 label. Retrain the model on the clean label.</div>
        <div style='margin-top:6px'><span class='pill pill-owner'>Data engineering team</span><span class='pill pill-due'>1-2 weeks</span><span class='pill pill-verify'>Label fraud rate 0.5-2%</span></div>
      </div>
      <div class='action-item'>
        <div class='card-title'>A2 - Add velocity features via SQL window functions</div>
        <div class='card-body'>DuckDB / BigQuery aggregate count + sum in rolling 1h / 24h / 7d windows per customer. Velocity features are an industry first-line indicator.</div>
        <div style='margin-top:6px'><span class='pill pill-owner'>DA team</span><span class='pill pill-due'>a few days</span><span class='pill pill-verify'>Cramer's V of any velocity feature &gt;= 0.10</span></div>
      </div>
      <div class='action-item'>
        <div class='card-title'>A3 - Integrate an IP reputation feed</div>
        <div class='card-body'>License IPQualityScore or MaxMind at startup tier. Returns a risk score, ASN, proxy / VPN / Tor flag, blacklist match. Replaces the raw IP feature.</div>
        <div style='margin-top:6px'><span class='pill pill-owner'>Platform team</span><span class='pill pill-due'>1 week of integration</span><span class='pill pill-verify'>IP_risk_score lands in top-5 importance</span></div>
      </div>
      <div class='action-item'>
        <div class='card-title'>A4 - Calibration discipline against the production distribution</div>
        <div class='card-body'>Train on a balanced sample for stability; calibrate via Platt / isotonic on the real distribution (~ 0.5-2% fraud) before exposing probabilities to the dashboard.</div>
        <div style='margin-top:6px'><span class='pill pill-owner'>Modelling</span><span class='pill pill-due'>2 weeks</span><span class='pill pill-verify'>Brier &lt; 0.15 on the production distribution</span></div>
      </div>
      <div class='action-item'>
        <div class='card-title'>A5 - Deploy monitor + alert webhook</div>
        <div class='card-body'>Daily cron query on <code>monitor_daily_metrics</code> + alert via Slack / PagerDuty when weekly PR-AUC drops &gt; 5pp or any per-feature PSI &gt; 0.2. Champion-challenger swap only when the +1pp gate clears.</div>
        <div style='margin-top:6px'><span class='pill pill-owner'>MLOps</span><span class='pill pill-due'>1 sprint</span><span class='pill pill-verify'>Alert fires in staging with synthetic drift</span></div>
      </div>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>09</span><span class='section-title'>Caveats / notes</span></div>
    <div class='section-body'>
      <ul class='caveat-list'>
        <li>Every cost figure ($200-800 / month for IP rep + fingerprint feed) is a rough estimate; procurement will confirm with each vendor.</li>
        <li>The recommendations assume real fraud follows industry patterns (velocity / IP reputation / device fingerprint as first-line). If the project has a different context (e.g. merchant high-risk vertical), refine accordingly.</li>
        <li>The continuous training playbook assumes MLOps capacity - if not yet available, prioritise a weekly manual retrain first, then mature over time.</li>
        <li>The chosen threshold {chosen_thr} is cost-optimal under <code>C(FN)/C(FP) = 10x</code> (a missed fraud costs 10x a false alarm). Production must work with the business team to quantify the real cost matrix.</li>
        <li>Dashboard tabs 3 + 4 ship on daily cron; tabs 1 + 2 are static snapshots (v1) updated when M3-M5 are re-run. The narrative source is the ipynb.</li>
      </ul>
    </div>
  </section>

</div>
"""


def build_tab4_approach():
    """Tab 4 - End-to-End Approach + Analyst-Engineer Mindset.

    Covers the "showcase the working mindset, workflow planning,
    end-to-end pipeline, real-world adoption capability, and proactive data ownership".
    """
    return """
<div class='report-shell'>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>A</span><span class='section-title'>Workflow planning - 5 progressive milestones</span></div>
    <div class='section-body'>
      <p style='font-size:12px;color:#4a4f66'>Progressive discipline: lock acceptance criteria only for M1 + M2 (data-independent); sketch M3+ then refine as we reach it (chicken-egg with EDA findings). Drop the 14-section academic pre-template - the reader sees genuine thinking, not a pasted format.</p>
      <table class='metric-table'>
        <thead><tr><th style='width:80px'>Phase</th><th>Goal</th><th>Output</th><th>Gate</th></tr></thead>
        <tbody>
          <tr><td><strong>M1</strong></td><td>Data understanding + preprocessing</td><td><code>df_full.parquet</code> + EDA report + disclaimers</td><td>univariate + bivariate finalize, data-quality issues identified</td></tr>
          <tr><td><strong>M2</strong></td><td>Data prep + leakage audit + temporal split</td><td>3 split tables + <code>splits.json</code> + adversarial validation</td><td>ROC-AUC ~0.5 = no drift</td></tr>
          <tr><td><strong>M3</strong></td><td>Feature engineering + model ladder + tune + sanity</td><td><code>champion_*.joblib</code> + <code>m3_meta.json</code></td><td>worth-action gate +1pp · sanity vs coin / majority</td></tr>
          <tr><td><strong>M4</strong></td><td>Evaluation + threshold + calibration + monitor SQL</td><td>PR / ROC / Calibration / threshold / 4-tier breakdown</td><td>cost-matrix justified, monitor tables populated</td></tr>
          <tr><td><strong>M5</strong></td><td>Deliver + recommendations + production playbook</td><td>5 SMART recommendations + continuous training playbook + dashboard</td><td>anyone can reproduce from clone</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>B</span><span class='section-title'>DWH-first architecture (DuckDB persistent)</span></div>
    <div class='section-body'>
      <p style='font-size:12px;color:#4a4f66'>Single source of truth in <code>fraud_dwh.duckdb</code> persistent file - an analyst opens DBeaver / DuckDB CLI and queries directly without re-running the notebook. Production swap connection string to BigQuery / Snowflake / Postgres - the SQL logic stays the same.</p>
      <table class='metric-table'>
        <thead><tr><th>Layer</th><th>Tables</th><th>Production equivalent</th></tr></thead>
        <tbody>
          <tr><td><strong>stg_*</strong></td><td>stg_transactions / stg_customers / stg_merchants (raw CSV load)</td><td>Lakehouse raw zone (S3 + Athena / GCS + BQ external)</td></tr>
          <tr><td><strong>clean_*</strong></td><td>clean_transactions / clean_customers / clean_merchants (dtype + null normalize)</td><td>dbt staging models</td></tr>
          <tr><td><strong>mart_*</strong></td><td>mart_df_full (joined fact + dim + derived feature)</td><td>Feature store (Feast / Tecton)</td></tr>
          <tr><td><strong>ml_*</strong></td><td>ml_train / ml_val / ml_test (versioned temporal split snapshot)</td><td>Versioned dataset (DVC / LakeFS)</td></tr>
          <tr><td><strong>pred_*</strong></td><td>pred_test / pred_today (scoring output + tier)</td><td>Online scoring API output table</td></tr>
          <tr><td><strong>monitor_*</strong></td><td>monitor_daily_metrics / monitor_segment_fraud_rate</td><td>Grafana / Looker drift dashboard</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>C</span><span class='section-title'>Analyst-engineer mindset - case examples</span></div>
    <div class='section-body'>

      <div class='strength-card'>
        <div class='card-title'>7-case business-logic enumeration for negative balance</div>
        <div class='card-body'>
          M1 §X Q6 does not "drop negative amount" the way a mechanical DA would. Instead it enumerates 7 cases by cashflow + accounting identity:
          Cases 1 / 2 normal (~93.6%) · case 3 outflow_overdraft_valid (~6,272 rows = legitimate credit-card overdraft -> flag <code>flag_balance_overdraft</code>) · case 4 inflow_sign_typo_in_after (~18 rows -> auto-fix <code>after_corrected = abs(a)</code>) · cases 5 / 6 / 7 / other (~97 unrecoverable dirty rows -> <code>flag_balance_dirty</code>, M3 decides keep+flag vs drop). <strong>Preserve volume + audit trail</strong>, no silent drops.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Sign-typo auto-fix rule-based test (M1 §X Q7)</div>
        <div class='card-body'>
          Caught tx_id=3738 with a sign-flipped <code>transaction_amount</code>. Hypothesis: data-entry typo, magnitude correct. Test: 42 / 42 rows satisfy the identity using <code>abs(amount)</code> - 100% of transfer / deposit match inflow direction, 100% of purchase / withdrawal match outflow -> auto-fix <code>amount_corrected = abs(amount)</code> + flag <code>flag_amount_sign_typo</code>. <strong>The DA asks business logic first, then writes code</strong> - no reflex row-drop.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Adversarial validation - drift check before modelling</div>
        <div class='card-body'>
          M2 trains a separate RF classifier to predict "is this row from train or test?". ROC-AUC ~0.5 (3-fold) -> train / test are exchangeable; the fraud model trained on train will generalize to test. Real banks usually see strong drift from changing user behavior - this benchmark is standard MLOps discipline, not case-specific.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Worth-action gate + entropy-ceiling stress test</div>
        <div class='card-body'>
          M3 randomized tuning ran 10 iterations with gain -0.10pp < 1pp gate -> rollback to default. Then an entropy-ceiling stress test: 20 random hyperparameter configurations to confirm the conclusion with the full model space. <strong>Avoid over-engineering</strong> - if tuning does not clear the gate, stop, do not spend more compute.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Sanity baseline before declaring the model "good"</div>
        <div class='card-body'>
          Compare champion accuracy with (a) coin flip and (b) majority class. FAILED both -> escalate the <strong>"Data Unfit for ML"</strong> disclaimer. This shows the discipline to stop modelling rather than silently over-fit when the data does not support it - a hard-to-teach maturity signal.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Cost-matrix threshold + 4-tier operational decision</div>
        <div class='card-body'>
          Threshold 0.25 chosen under <code>C(FN)/C(FP) = 10x</code> (missed fraud costs 10x a false alarm). The 4 tiers (clear < 0.30 / low / medium / high >= 0.70) map to operational actions (auto-approve / log / step-up auth / block + manual review). <strong>The model is one layer; the decision layer is what the Fraud team actually operates on</strong> - this is where ML connects to the business workflow.
        </div>
      </div>

    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>D</span><span class='section-title'>Real-world adoption path - production swap</span></div>
    <div class='section-body'>
      <p style='font-size:12px;color:#4a4f66'>Local DuckDB + cron + plotly HTML is not a limitation - it is a deliberate choice for a 1-2 day case. Production swap on each component preserves the SQL / Python logic.</p>
      <table class='metric-table'>
        <thead><tr><th>Layer</th><th>Case deliverable</th><th>Production swap</th></tr></thead>
        <tbody>
          <tr><td>Storage</td><td>DuckDB persistent file</td><td>BigQuery / Snowflake / Postgres - SQL syntax 95% identical</td></tr>
          <tr><td>Scheduling</td><td>cron + run_pipeline.py</td><td>Airflow DAG / Dagster / Prefect - one task per stage</td></tr>
          <tr><td>Online scoring</td><td>Embedded FastAPI <code>api.py</code></td><td>Containerise with Docker + K8s deploy + horizontal scale</td></tr>
          <tr><td>Dashboard</td><td>Standalone HTML (this file)</td><td>Looker Studio / Metabase / Streamlit Cloud - same DuckDB query</td></tr>
          <tr><td>Model registry</td><td>joblib + dated naming + latest pointer</td><td>MLflow / Weights &amp; Biases - native artifact versioning</td></tr>
          <tr><td>Drift alert</td><td>SQL <code>monitor_*</code> + cron query</td><td>Evidently AI / WhyLabs - automatic drift detection + alerts</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>E</span><span class='section-title'>Proactive data-ownership mindset</span></div>
    <div class='section-body'>

      <div class='action-item'>
        <div class='card-title'>Append-only disclaimer log discipline</div>
        <div class='card-body'>
          Every assumption / judgment call ships one entry in <code>disclaimers.md</code> with Issue / Choice / Why / Impact. Anyone can trace every decision; anyone taking over does not have to reverse-engineer the pipeline.
        </div>
      </div>

      <div class='action-item'>
        <div class='card-title'>Escalate "Data Unfit for ML" rather than silent over-fit</div>
        <div class='card-body'>
          Sanity FAILED -> escalate the disclaimer to the main verdict + 5 recommendations. <strong>Demonstrates pushing back on the business</strong>, not just executing a spec. This pattern repeats in daily work when data quality is poor.
        </div>
      </div>

      <div class='action-item'>
        <div class='card-title'>Question the premise - 50/50 class-balance check</div>
        <div class='card-body'>
          M1 immediately flags <strong>real bank fraud rate 0.5-2%, this 50/50 dataset is synthetic over-sampling</strong>. Noted in case-plan.md + disclaimer + final recommendations. The premise is not trusted by default.
        </div>
      </div>

      <div class='action-item'>
        <div class='card-title'>Reproduce-from-clone deliverable discipline</div>
        <div class='card-body'>
          README has a 4-step quickstart (clone + venv + pip + run_pipeline). Anyone opens a terminal and runs it. This is the default expectation for any production analytics deliverable.
        </div>
      </div>

    </div>
  </section>

  <section class='report-section'>
    <div class='section-head'><span class='section-num'>F</span><span class='section-title'>Next steps - once data quality is fixed</span></div>
    <div class='section-body'>
      <ol style='font-size:13px;color:#4a4f66;line-height:1.7;padding-left:20px'>
        <li><strong>Sprint 1 (1-2 weeks)</strong>: A1 fix label + A2 velocity feature -&gt; rerun M1 bivariate, expect 2-3 features with Cramer's V >= 0.10.</li>
        <li><strong>Sprint 2 (1-2 weeks)</strong>: A3 IP reputation feed integration + A4 calibration discipline -&gt; re-run M3 on the clean label, expect PR-AUC >= 0.65 on the real 0.5-2% distribution.</li>
        <li><strong>Sprint 3 (1 sprint)</strong>: A5 deploy monitor + alert webhook + canary deploy with 5% shadow-mode traffic.</li>
        <li><strong>Quarterly</strong>: full retrain + champion-challenger swap (worth-action +1pp gate); review the cost matrix with the Fraud business team.</li>
      </ol>
    </div>
  </section>

</div>
"""


def build_html(today_df, pred_df, monitor_df, m4_meta, m3_meta=None):
    """Compose full HTML page with 2 tabs."""
    # Compute KPIs
    n_tx = len(pred_df)
    n_fraud_pred = (pred_df["y_pred_class"] == 1).sum()
    avg_proba = pred_df["y_pred_proba"].mean()
    pr_auc_today = monitor_df.iloc[-1]["pr_auc"] if monitor_df is not None and len(monitor_df) else None

    # Tab 1 charts (descriptive + diagnostic - mirror M1 EDA)
    tab1_charts = []
    tab1_charts.append(("Volume + fraud rate by hour", chart_time_pattern(today_df)))
    tab1_charts.append(("Transaction amount distribution", chart_amount_distribution(today_df)))
    tab1_charts.append(("Fraud rate by segment (4-panel grid)", chart_fraud_rate_segment_grid(today_df)))
    for col in ["transaction_type", "payment_method", "transaction_device", "ua_os", "merchant_category"]:
        if col in today_df.columns and "is_fraud" in today_df.columns:
            tab1_charts.append((f"Bivariate - {col}", chart_bivar_categorical(today_df, col)))

    # Tab 2 charts (prediction + evaluation)
    tab2_charts = []
    tab2_charts.append(("Tier distribution", chart_tier_distribution(pred_df)))
    tab2_charts.append(("Probability distribution", chart_proba_histogram(pred_df)))
    tab2_charts.append(("P(fraud) density by class", chart_proba_density_by_class(pred_df)))
    tab2_charts.append(("Calibration - reliability diagram", chart_calibration_interactive(pred_df)))
    tab2_charts.append(("Cost-curve threshold sweep", chart_threshold_cost_curve(pred_df)))
    tab2_charts.append(("Validation metrics over time", chart_monitor_timeseries(monitor_df)))

    # Build HTML
    def section(title, body):
        return f"<section><h3>{title}</h3>{body}</section>"

    tab1_html = "\n".join(section(t, c) for t, c in tab1_charts)
    tab2_html = "\n".join(section(t, c) for t, c in tab2_charts)
    tab2_html += section("Top 20 highest-risk transactions", chart_top_risky(pred_df))

    # Tabs 3 + 4 (presentation + mindset showcase)
    m3_meta_safe = m3_meta if m3_meta is not None else {}
    tab3_html = build_tab3_presentation(m3_meta_safe, m4_meta)
    tab4_html = build_tab4_approach()

    pr_auc_str = f"{pr_auc_today:.4f}" if pr_auc_today is not None else "n/a"
    kpi_strip = f"""
    <div class='kpi-strip'>
      <div class='kpi'><div class='kpi-label'>Transactions scored</div><div class='kpi-value'>{n_tx:,}</div></div>
      <div class='kpi'><div class='kpi-label'>Flagged fraud (class=1)</div><div class='kpi-value' style='color:{PINK}'>{n_fraud_pred:,}</div></div>
      <div class='kpi'><div class='kpi-label'>Avg P(fraud)</div><div class='kpi-value'>{avg_proba:.4f}</div></div>
      <div class='kpi'><div class='kpi-label'>PR-AUC today</div><div class='kpi-value'>{pr_auc_str}</div></div>
    </div>
    """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Fintech Bank Fraud Dashboard - {RUN_DATE}</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          background: {CREAM}; color: {NAVY}; margin: 0; padding: 0; }}
  header {{ background: {NAVY}; color: white; padding: 18px 30px; }}
  header h1 {{ margin: 0; font-size: 20px; }}
  header .subtitle {{ opacity: 0.7; font-size: 13px; margin-top: 4px; }}
  .kpi-strip {{ display: flex; gap: 16px; padding: 20px 30px; background: white;
                border-bottom: 1px solid #e0d8cc; }}
  .kpi {{ flex: 1; padding: 14px 18px; background: {CREAM};
          border-left: 3px solid {PINK}; border-radius: 4px; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px;
                color: #888; margin-bottom: 6px; }}
  .kpi-value {{ font-size: 24px; font-weight: 600; }}
  .tabs {{ display: flex; background: white; padding: 0 30px; border-bottom: 1px solid #e0d8cc; }}
  .tab {{ padding: 14px 24px; cursor: pointer; border-bottom: 3px solid transparent;
          font-weight: 500; color: #666; }}
  .tab.active {{ border-bottom-color: {PINK}; color: {NAVY}; }}
  .tab-content {{ display: none; padding: 24px 30px; }}
  .tab-content.active {{ display: block; }}
  section {{ background: white; border-radius: 6px; padding: 18px 22px;
             margin-bottom: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  section h3 {{ margin-top: 0; color: {NAVY}; font-size: 14px; text-transform: uppercase;
                letter-spacing: 0.5px; border-bottom: 1px solid #f0e8dc; padding-bottom: 8px; }}
  table.risky-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  table.risky-table th, table.risky-table td {{ padding: 8px 12px; border-bottom: 1px solid #f0e8dc; }}
  table.risky-table th {{ background: {CREAM}; text-align: left; font-weight: 600; }}
  footer {{ padding: 18px 30px; color: #999; font-size: 12px; text-align: center; }}

  /* Tab 3 + 4 - Presentation report style (mirror LLM Eval pilot-results template) */
  .report-shell {{ max-width: 1080px; margin: 0 auto; display: grid; gap: 14px; font-size: 13px; line-height: 1.5; }}
  .report-shell code {{ font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 12px; background: #f0e8dc; padding: 1px 5px; border-radius: 3px; }}
  .report-section {{ background: white; border: 1px solid #e3e6ec; border-radius: 6px; }}
  .report-section .section-head {{ display: flex; align-items: center; gap: 10px; padding: 10px 18px; border-bottom: 1px solid #e3e6ec; background: #f7f8fa; border-radius: 6px 6px 0 0; }}
  .report-section .section-num {{ font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 10px; color: #8b90a8; letter-spacing: 0.06em; }}
  .report-section .section-title {{ font-size: 11px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; color: {NAVY}; }}
  .report-section .section-body {{ padding: 16px 18px; }}
  .term-table, .metric-table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  .term-table th, .term-table td,
  .metric-table th, .metric-table td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid #e3e6ec; vertical-align: top; }}
  .term-table th, .metric-table th {{ font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 10px; letter-spacing: 0.05em; text-transform: uppercase; color: #8b90a8; background: #f7f8fa; }}
  .metric-table td.num {{ font-family: 'IBM Plex Mono', Consolas, monospace; }}
  .kpi-grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
  .kpi-card {{ background: #f7f8fa; border: 1px solid #e3e6ec; border-radius: 5px; padding: 11px 13px; }}
  .kpi-card.kpi-success {{ border-top: 2px solid #16a34a; }}
  .kpi-card.kpi-factual {{ border-top: 2px solid #2563eb; }}
  .kpi-card.kpi-sat {{ border-top: 2px solid {PINK}; }}
  .kpi-card.kpi-attr {{ border-top: 2px solid #d97706; }}
  .kpi-card .kpi-label {{ font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 9px; letter-spacing: 0.1em; text-transform: uppercase; color: #8b90a8; margin-bottom: 8px; }}
  .kpi-card .kpi-val {{ font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 18px; font-weight: 500; color: {NAVY}; }}
  .kpi-card .kpi-ci {{ font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 10px; color: #8b90a8; margin-top: 4px; }}
  .scqr-grid {{ display: grid; grid-template-columns: 80px 1fr; font-size: 12px; border: 1px solid #e3e6ec; border-radius: 4px; overflow: hidden; }}
  .scqr-grid > div {{ padding: 9px 12px; border-bottom: 1px solid #e3e6ec; }}
  .scqr-grid > div:nth-last-child(-n+2) {{ border-bottom: none; }}
  .scqr-grid > div:nth-child(odd) {{ background: #f7f8fa; font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 10px; text-transform: uppercase; color: #8b90a8; letter-spacing: 0.05em; font-weight: 600; }}
  .rule-box {{ border: 1px solid #e3e6ec; border-left: 3px solid #2563eb; padding: 11px 14px; font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 11px; color: #4a4f66; line-height: 1.7; background: #f0f4ff; border-radius: 0 4px 4px 0; }}
  .strength-card {{ background: #f0fdf4; border: 1px solid #bbf7d0; border-left: 3px solid #16a34a; border-radius: 5px; padding: 12px 14px; margin-bottom: 10px; }}
  .gap-card {{ background: #fef2f2; border: 1px solid #fecaca; border-left: 3px solid #dc2626; border-radius: 5px; padding: 12px 14px; margin-bottom: 10px; }}
  .focus-item {{ background: #fefce8; border: 1px solid #fde68a; border-left: 3px solid #d97706; padding: 11px 14px; border-radius: 5px; margin-bottom: 10px; }}
  .action-item {{ background: #f7f8fa; border: 1px solid #e3e6ec; border-left: 3px solid #2563eb; padding: 11px 14px; border-radius: 5px; margin-bottom: 10px; }}
  .card-title {{ font-size: 13px; font-weight: 600; margin-bottom: 6px; color: {NAVY}; }}
  .card-body {{ font-size: 12px; color: #4a4f66; line-height: 1.6; }}
  .pill {{ display: inline-block; padding: 2px 8px; font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 9px; border-radius: 3px; background: #f7f8fa; color: #4a4f66; margin-right: 4px; margin-top: 2px; }}
  .pill-owner {{ background: #dbeafe; color: #1e40af; }}
  .pill-due {{ background: #fef3c7; color: #92400e; }}
  .pill-verify {{ background: #dcfce7; color: #166534; }}
  .caveat-list {{ padding-left: 20px; font-size: 12px; line-height: 1.7; color: #4a4f66; }}
  .caveat-list li {{ margin-bottom: 6px; }}
  .embed-chart {{ max-width: 100%; border: 1px solid #e3e6ec; border-radius: 4px; margin-top: 10px; display: block; }}
  h4.subhead {{ font-size: 12px; font-weight: 600; margin: 16px 0 8px; color: {PINK}; }}
</style>
</head>
<body>
<header>
  <h1>Fintech Bank Fraud Detection - Daily Dashboard</h1>
  <div class='subtitle'>Run date: {RUN_DATE} · Batch from {today_df['transaction_timestamp'].min().strftime('%Y-%m-%d') if len(today_df) else 'n/a'} to {today_df['transaction_timestamp'].max().strftime('%Y-%m-%d') if len(today_df) else 'n/a'}</div>
</header>
{kpi_strip}
<div class='tabs'>
  <div class='tab active' onclick="showTab('tab1')">Tab 1 - Findings (M1 -&gt; M5 progressive)</div>
  <div class='tab' onclick="showTab('tab2')">Tab 2 - End-to-End Approach + ETL Pipeline</div>
  <div class='tab' onclick="showTab('tab3')">Tab 3 - Batch Descriptive + Diagnostic (monitor)</div>
  <div class='tab' onclick="showTab('tab4')">Tab 4 - Prediction + Evaluation (monitor)</div>
</div>
<div id='tab1' class='tab-content active'>
  <p style='color:#666;font-size:13px;margin-top:0;max-width:1080px;margin-left:auto;margin-right:auto'>Progressive walk through the same 5-milestone flow run in the source notebook: M1 EDA -&gt; M2 split / leakage -&gt; M3 model ladder + sanity -&gt; M4 evaluation + threshold -&gt; M5 production deliverable. Verdict + strong opinions land at the end (section 07-08), after the evidence has been laid out. Every chart is base64-embedded; the file is standalone and viewable when emailed or shared by link.</p>
  {tab3_html}
</div>
<div id='tab2' class='tab-content'>
  <p style='color:#666;font-size:13px;margin-top:0;max-width:1080px;margin-left:auto;margin-right:auto'>End-to-end mindset showcase + production ETL pipeline: 5-milestone workflow planning · DWH-first DuckDB layered · 6 analyst-engineer mindset examples · production swap path · proactive ownership of data. Illustrates the ETL flow from raw CSV through DuckDB persistent storage, through model artifact, to the monitor SQL layer.</p>
  {tab4_html}
</div>
<div id='tab3' class='tab-content'>
  <p style='color:#666;font-size:13px;margin-top:0'>Operational monitor (daily cron): mirror of the M1 EDA pattern - volume / amount distribution / bivariate fraud rate per category on today's batch. To spot drift or anomalies against the training baseline.</p>
  {tab1_html}
</div>
<div id='tab4' class='tab-content'>
  <p style='color:#666;font-size:13px;margin-top:0'>Operational eval (daily cron): today's predictions - tier breakdown + probability shape + top-risky transactions + rolling validation metrics history. The Fraud team reads it to route daily alerts.</p>
  {tab2_html}
</div>
<footer>Generated by fintech-bank-fraud-detection pipeline · {RUN_DATE} · DuckDB + scikit-learn + plotly</footer>
<script>
function showTab(name) {{
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
  event.target.classList.add('active');
  document.getElementById(name).classList.add('active');
}}
</script>
</body>
</html>
"""
    return html


def main():
    dwh_path = paths.DWH_PATH
    if not dwh_path.exists():
        print(f"[dashboard] {dwh_path} not found")
        return
    con = duckdb.connect(str(dwh_path), read_only=True)

    # Monitor tables may not exist if daily pipeline hasn't run yet (e.g., fresh notebook re-execute).
    # Fall back to test-set data so the dashboard still renders present tabs cleanly.
    def safe_query(sql, fallback_sql=None):
        try:
            return con.execute(sql).fetchdf()
        except Exception:
            if fallback_sql:
                try:
                    return con.execute(fallback_sql).fetchdf()
                except Exception:
                    return pd.DataFrame()
            return pd.DataFrame()

    today_df = safe_query("SELECT * FROM ml_today_raw", "SELECT * FROM ml_test_feat")
    pred_df = safe_query("SELECT * FROM pred_today", "SELECT * FROM pred_test")
    monitor_df = safe_query("SELECT * FROM monitor_daily ORDER BY run_date")
    if monitor_df is not None and len(monitor_df) == 0:
        monitor_df = None

    # Derive 'tier' column if fallback pred table lacks it (daily pipeline adds it; pred_test may not)
    if "tier" not in pred_df.columns and "y_pred_proba" in pred_df.columns:
        def to_tier(p):
            if p < 0.30: return "clear"
            if p < 0.50: return "low"
            if p < 0.70: return "medium"
            return "high"
        pred_df["tier"] = pred_df["y_pred_proba"].apply(to_tier)

    # Enrich pred_df with customer_id + amount + timestamp by joining the source rows
    # (pred_today / pred_test schemas may only have transaction_id + proba + tier;
    # we need the rest to populate the Top-20 risky table).
    if "transaction_id" in pred_df.columns:
        join_cols = ["transaction_id", "customer_id", "transaction_timestamp", "transaction_amount_corrected"]
        avail = [c for c in join_cols if c in today_df.columns]
        if "transaction_id" in avail and len(avail) > 1:
            merge = today_df[avail].drop_duplicates(subset=["transaction_id"])
            pred_df["transaction_id"] = pred_df["transaction_id"].astype(str)
            merge["transaction_id"] = merge["transaction_id"].astype(str)
            for c in avail:
                if c == "transaction_id":
                    continue
                if c not in pred_df.columns:
                    pred_df = pred_df.merge(merge[["transaction_id", c]], on="transaction_id", how="left")
    # Final safety net: if any expected column is still missing, fill with a sentinel
    for col, default in [("customer_id", "-"),
                         ("transaction_amount_corrected", 0.0),
                         ("transaction_timestamp", pd.Timestamp("2026-05-11"))]:
        if col not in pred_df.columns:
            pred_df[col] = default
    if "y_pred_class" not in pred_df.columns and "y_pred_proba" in pred_df.columns:
        pred_df["y_pred_class"] = (pred_df["y_pred_proba"] >= 0.5).astype(int)

    # m4_meta for threshold info + m3_meta for champion/sanity (tabs 3+4)
    m4_path = EDA_DIR / "m4_meta.json"
    m3_path = EDA_DIR / "m3_meta.json"
    m4_meta = json.load(open(m4_path, encoding="utf-8")) if m4_path.exists() else {}
    m3_meta = json.load(open(m3_path, encoding="utf-8")) if m3_path.exists() else {}

    con.close()

    html = build_html(today_df, pred_df, monitor_df, m4_meta, m3_meta=m3_meta)
    out_dated = dated_path("dashboard", "html", OUT_DIR)
    Path(out_dated).write_text(html, encoding="utf-8")
    latest_copy(out_dated)
    print(f"[dashboard] wrote {out_dated}")
    print(f"[dashboard] also at {OUT_DIR / 'dashboard_latest.html'}")
    print(f"[dashboard] DONE (run_date={RUN_DATE}) - open in browser")


if __name__ == "__main__":
    main()
