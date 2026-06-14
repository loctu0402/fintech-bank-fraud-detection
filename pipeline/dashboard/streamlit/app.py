"""Streamlit entry - Fintech Bank Fraud monitoring dashboard.

Run from project root::

    streamlit run pipeline/dashboard/streamlit/app.py

Layout: header + KPI strip + sidebar filters + 2 tabs (batch / evaluation).
Wraps the shared ``data_loader`` and chart factories so the same logic
powers the static Presentation HTML and this live app.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow `streamlit run pipeline/dashboard/streamlit/app.py` from project root.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.io_utils import RUN_DATE  # noqa: E402

from pipeline.dashboard.data_loader import load_warehouse, load_meta  # noqa: E402
from pipeline.dashboard.streamlit import tab1_batch, tab2_eval  # noqa: E402
from pipeline.dashboard.theme import PINK, NAVY  # noqa: E402


# ---------- Page configuration ------------------------------------------------------

st.set_page_config(
    page_title=f"Fraud Monitoring - {RUN_DATE}",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    f"<h1 style='margin-bottom:4px;color:{NAVY}'>Fintech Bank Fraud Detection - Monitoring</h1>"
    f"<p style='color:#666;margin-top:0;font-size:13px'>"
    f"Run date <code>{RUN_DATE}</code> · Source: DuckDB warehouse · "
    f"Interactive - pair with the static Presentation HTML for stakeholder share."
    f"</p>",
    unsafe_allow_html=True,
)

# ---------- Orientation block (read first) ------------------------------------------

with st.expander("What this dashboard is - read first (3 lines + glossary)", expanded=False):
    st.markdown(
        "**What it shows** - today's scored batch + the model's predictions, broken into "
        "a descriptive layer (volume, demographics, segments), a diagnostic layer "
        "(statistical significance per feature), and an evaluation layer (tier breakdown, "
        "calibration, top-N risky transactions).\n\n"
        "**Who reads it** - fraud-ops watching the daily stream, plus the DA / DS team "
        "sanity-checking the model before promoting any threshold change.\n\n"
        "**How to use it** - move the probability-threshold slider in the sidebar; "
        "the KPI strip and the tier breakdown recompute live. Read each tab top-to-bottom; "
        "every section closes with a one-line takeaway."
    )

    st.markdown("##### Filter glossary")
    st.markdown(
        "- **Probability threshold** - the cutoff at which a transaction is flagged. "
        "Above this value goes to the `low / medium / high` tiers; below it stays `clear` "
        "and auto-approves. Default = the M4 cost-optimal value.\n"
        "- **Tier** - the operator-facing class derived from the probability "
        "(`clear` = auto-approve, `low` = batch review, `medium` = OTP step-up, "
        "`high` = block + investigate).\n"
        "- **Min transaction amount** - floor on the top-N risky table so small-ticket "
        "noise does not crowd out high-value cases."
    )

    st.markdown("##### Metric glossary")
    st.markdown(
        "- **Fraud rate** - share of fraud transactions in the group of interest. "
        "Population baseline today is shown in the KPI strip.\n"
        "- **PR-AUC** - area under precision-recall curve; the standard fraud metric. "
        "Higher = better; 0.5 is a coin flip; the champion here sits at ~0.51.\n"
        "- **Cramer's V** - association strength of a category vs fraud, in [0, 1]; "
        "< 0.05 negligible, 0.05-0.10 small, 0.10-0.25 medium, >= 0.25 strong.\n"
        "- **Cohen's d** - separation between fraud and non-fraud means in pooled-std "
        "units; |d| < 0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, >= 0.8 large."
    )

    st.markdown("##### How to act on what you see")
    st.markdown(
        "- KPI strip changes dramatically vs prior days (volume jumps 3x, fraud rate "
        "doubles) -> investigate the upstream feed before trusting the model output.\n"
        "- Top-N risky table dominated by one customer / one IP octet -> open a manual "
        "case investigation; the model may be reflecting a real ring.\n"
        "- Cramer's V or |Cohen's d| chart shows a previously-flat feature crossing the "
        "small-effect threshold -> hand off to ML for feature-engineering review.\n"
        "- PR-AUC drops > 5 pp vs prior 30-day baseline -> freeze auto-promotion + "
        "trigger the retraining playbook (see `docs/DEPLOY.md`)."
    )


# ---------- Cached data load --------------------------------------------------------

@st.cache_data(ttl=300, show_spinner="Loading warehouse…")
def _cached_warehouse():
    return load_warehouse()


@st.cache_data(ttl=300)
def _cached_meta():
    return load_meta()


frames = _cached_warehouse()
meta = _cached_meta()
today_df: pd.DataFrame = frames["today_df"]
pred_df: pd.DataFrame = frames["pred_df"]
monitor_df = frames["monitor_df"]

if today_df is None or len(today_df) == 0:
    st.error(
        "DuckDB warehouse not found or empty. "
        "Run `python pipeline/run_daily.py` first to populate the tables."
    )
    st.stop()


# ---------- Sidebar - live filters --------------------------------------------------

st.sidebar.header("Filters (live)")
chosen_thr = meta.get("m4", {}).get("chosen_threshold", 0.25)
threshold = st.sidebar.slider(
    "Probability threshold", 0.0, 1.0, float(chosen_thr), 0.05,
    help="Recomputes tier breakdown + flagged count on change.")
tier_filter = st.sidebar.multiselect(
    "Tier", ["clear", "low", "medium", "high"],
    default=["medium", "high"],
    help="Filter the top-N risky table by tier.")
min_amount = st.sidebar.number_input(
    "Min transaction amount", value=0.0, step=100.0,
    help="Floor on the top-N risky table.")

st.sidebar.divider()
st.sidebar.caption(
    f"Champion: `{meta.get('m3', {}).get('champion_name', 'LR')}` · "
    f"Sanity: **{meta.get('m3', {}).get('sanity_status', 'FAIL')}** · "
    f"Chosen threshold: `{chosen_thr}`"
)


# ---------- KPI strip ---------------------------------------------------------------

n_tx = len(pred_df)
n_flagged = int((pred_df["y_pred_proba"] >= threshold).sum()) if "y_pred_proba" in pred_df.columns else 0
avg_proba = float(pred_df["y_pred_proba"].mean()) if "y_pred_proba" in pred_df.columns else float("nan")
pr_auc_today = None
if monitor_df is not None and len(monitor_df):
    last = monitor_df.iloc[-1]
    if "pr_auc" in last:
        pr_auc_today = float(last["pr_auc"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions scored", f"{n_tx:,}")
c2.metric(
    "Flagged ≥ threshold",
    f"{n_flagged:,}",
    f"{n_flagged / n_tx * 100:.2f}%" if n_tx else "n/a",
)
c3.metric(
    "Avg P(fraud)",
    f"{avg_proba:.4f}" if pd.notna(avg_proba) else "n/a",
)
c4.metric(
    "PR-AUC latest",
    f"{pr_auc_today:.4f}" if pr_auc_today is not None else "n/a",
    help="From monitor_daily; n/a until the daily pipeline populates it.",
)


# ---------- Tabs --------------------------------------------------------------------

tab1, tab2 = st.tabs(["Batch Descriptive + Diagnostic", "Prediction + Evaluation"])

with tab1:
    tab1_batch.render(today_df)

with tab2:
    tab2_eval.render(pred_df, monitor_df,
                      threshold=threshold,
                      tier_filter=tier_filter,
                      min_amount=min_amount)


st.caption(
    f"`streamlit run pipeline/dashboard/streamlit/app.py` · "
    f"Plotly + DuckDB · MoMo theme"
)
