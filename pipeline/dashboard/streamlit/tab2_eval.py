"""Tab 2 - Prediction + Evaluation.

Sections follow a question-based flow matched to Tab 1's pattern. Each
section opens with what it answers and closes with a one-line takeaway.

F: How are predictions distributed today?  (tier breakdown, proba shape)
G: Is the score still calibrated?           (reliability diagram)
H: Where is the cost-optimal threshold?     (cost curve sweep)
I: Which transactions need attention now?   (top-N risky table)
J: Is the model still working over time?    (validation metric history)
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components import plotly_charts as charts


def _takeaway(text: str) -> None:
    st.caption(f"-> takeaway: {text}")


def _render_or_caption(result) -> None:
    """Render a plotly figure or surface a helpful caption when the chart helper
    returned an HTML fallback string."""
    if isinstance(result, str):
        st.caption(result.replace("<p><em>", "").replace("</em></p>", ""))
    else:
        st.plotly_chart(result, use_container_width=True)


def render(pred_df: pd.DataFrame, monitor_df: pd.DataFrame | None,
           threshold: float, tier_filter: list[str], min_amount: float) -> None:

    if pred_df is None or len(pred_df) == 0:
        st.warning("No predictions loaded - run the scoring stage first.")
        return

    # ---------- Section F - How are predictions distributed today? ----------
    st.subheader("F. How are predictions distributed today?")
    st.markdown(
        "Tier breakdown + probability shape. The threshold slider in the "
        "sidebar live-recomputes the tier counts and the flagged total. "
        "Use this to size the daily review workload before opening any case."
    )
    _render_or_caption(charts.tier_distribution(pred_df, threshold=threshold))
    _takeaway(
        "Most transactions sit in the medium tier - probas hover around 0.5, "
        "which is consistent with the dataset's 50/50 class balance and "
        "confirms why M3 calls the dataset unfit for production ML."
    )

    _render_or_caption(charts.proba_histogram(pred_df, threshold=threshold))
    _takeaway(
        "Probability distribution is tight around 0.5 with little spread - "
        "low-information predictions. A real production model would show a "
        "long tail of high-confidence fraud (proba > 0.9) which is absent here."
    )

    _render_or_caption(charts.proba_density_by_class(pred_df))
    _takeaway(
        "Fraud and non-fraud densities overlap almost completely under the "
        "tier boundaries - no class separation at the prediction level."
    )

    st.divider()

    # ---------- Section G - Is the score still calibrated? ----------
    st.subheader("G. Is the score still calibrated?")
    st.markdown(
        "Reliability diagram. A well-calibrated model has predicted "
        "probability ~= observed fraud rate inside each bin (points sit "
        "on the diagonal). Drift off the diagonal means the score loses "
        "its probabilistic meaning, even if accuracy holds."
    )
    _render_or_caption(charts.calibration_curve(pred_df))
    _takeaway(
        "If points wander off the diagonal, refit Platt or isotonic "
        "calibration on the last 30 days of (proba, y_true) pairs and "
        "persist the calibrator alongside the champion."
    )

    st.divider()

    # ---------- Section H - Where is the cost-optimal threshold? ----------
    st.subheader("H. Where is the cost-optimal threshold?")
    st.markdown(
        "Cost = `C_FN * FN + C_FP * FP` across the threshold sweep. Default "
        "ratio = 10 (one missed fraud costs 10x one false alarm). The vertical "
        "line marks the minimum-cost threshold; the four-tier cuts then "
        "live around it."
    )
    _render_or_caption(charts.threshold_cost_curve(pred_df))
    _takeaway(
        "Re-run this sweep whenever the business team updates the real cost "
        "matrix - the optimal threshold can shift several points and reshape "
        "the tier boundaries."
    )

    st.divider()

    # ---------- Section I - Which transactions need attention now? ----------
    st.subheader("I. Which transactions need attention now?")
    st.markdown(
        "Top-50 risky transactions after the sidebar filter. Sorted by "
        "P(fraud) descending. The sidebar tier multiselect + min-amount "
        "input narrow the list; columns are `transaction_id`, `customer_id`, "
        "`timestamp`, `amount`, `P(fraud)`, `tier`."
    )
    top = charts.top_risky_table_rows(pred_df, n=50,
                                       tier_filter=tier_filter,
                                       min_amount=min_amount)
    if len(top) == 0:
        st.info("No transactions match the current filter.")
    else:
        st.dataframe(top, hide_index=True, use_container_width=True)
    _takeaway(
        "Open an investigation when one customer / one IP octet1 dominates "
        "the table - the model may be reflecting a real fraud ring instead "
        "of independent draws."
    )

    st.divider()

    # ---------- Section J - Is the model still working over time? ----------
    st.subheader("J. Is the model still working over time?")
    st.markdown(
        "PR-AUC across daily runs. The dashed reference at 0.50 is the "
        "coin-flip floor. A drop > 5 pp vs the prior 30-day rolling baseline "
        "triggers the calibration / retrain playbook in `docs/DEPLOY.md`."
    )
    if monitor_df is not None and len(monitor_df):
        _render_or_caption(charts.monitor_history(monitor_df))
        _takeaway(
            "Sustained drift in observed-vs-predicted fraud rate is the "
            "earliest sign that the data layer changed under the model. "
            "Audit the upstream feed before retraining."
        )
    else:
        st.caption("Monitor table not yet populated - daily pipeline needs a few runs first.")
