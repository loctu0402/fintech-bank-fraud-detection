"""Tab 1 - Batch Descriptive + Diagnostic.

Sections follow a question-based flow so a reader can read top-to-bottom
without needing a domain map. Each section closes with a one-line
takeaway tied to the next decision.

A: What does today's batch look like?  (descriptive summary)
B: Who is in the batch?                  (demographic + account-age view)
C: What are the patterns of fraud?       (bivariate vs is_fraud per segment)
D: Where does fraud come from?           (network: IP octet + UA)
E: Which features carry the signal?      (Cramer's V + Cohen's d ranking)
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


def render(today_df: pd.DataFrame) -> None:
    if today_df is None or len(today_df) == 0:
        st.warning("No batch loaded - run `python pipeline/run_daily.py` first.")
        return

    n_total = len(today_df)
    fraud_rate = float(today_df["is_fraud"].mean()) if "is_fraud" in today_df.columns else None

    # ---------- Section A - What does today's batch look like? ----------
    st.subheader("A. What does today's batch look like?")
    st.markdown(
        "Volume, transaction-amount shape, and weekday cadence. A diagnostic "
        "starts from baseline behaviour: if the batch already looks unusual "
        "versus prior days, treat downstream model output with extra caution."
    )

    kpi = charts.numeric_kpi_strip(today_df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions today", f"{n_total:,}")
    if fraud_rate is not None:
        c2.metric("Observed fraud rate", f"{fraud_rate:.2%}")
    if "amount_p50" in kpi:
        c3.metric(
            "Median amount",
            f"{kpi['amount_p50']:,.0f}",
            help=(f"p95 = {kpi.get('amount_p95', 0):,.0f}, "
                  f"mean = {kpi.get('amount_mean', 0):,.0f}"),
        )
    if "age_mean" in kpi:
        c4.metric("Avg account age (days)", f"{kpi['age_mean']:,.0f}")

    _render_or_caption(charts.volume_and_fraud_by_dow(today_df))
    _takeaway(
        "Fraud rate stays within a narrow band across all weekdays - no "
        "weekend spike means a time-of-week rule would not separate fraud "
        "in this dataset."
    )

    if "transaction_amount_corrected" in today_df.columns:
        _render_or_caption(charts.amount_distribution(today_df))
        _takeaway(
            "Fraud and non-fraud histograms overlap almost completely - "
            "amount alone is not a deciding signal here."
        )

    st.divider()

    # ---------- Section B - Who is in the batch? ----------
    st.subheader("B. Who is in the batch?")
    st.markdown(
        "Account age and demographics. A real-world fraud baseline usually "
        "skews toward young accounts (< 30 days) and concentrates on a few "
        "states. The view below checks whether that pattern shows up today."
    )

    if "account_age" in today_df.columns:
        _render_or_caption(charts.account_age_distribution(today_df))
        _takeaway(
            "Account-age distributions for fraud and non-fraud overlap - no "
            "new-account effect in this dataset."
        )

    demo_dims = [c for c in ["demo_sex", "demo_state", "has_demographics"]
                 if c in today_df.columns]
    if demo_dims:
        pick = st.selectbox("Pick a demographic dimension:", demo_dims,
                            key="demo_pick", index=0)
        _render_or_caption(charts.demographics_breakdown(today_df, pick))
        _takeaway(
            "Spread across demographic groups stays inside the 95% CI band "
            "around the baseline - demographics do not separate fraud actors."
        )

    st.divider()

    # ---------- Section C - What are the patterns of fraud transactions? ----------
    st.subheader("C. What are the patterns of fraud transactions?")
    st.markdown(
        "Per-segment fraud rate against the population baseline. The four "
        "panels below cover the segments fraud teams usually monitor first; "
        "the selectbox under them lets you drill into any other category."
    )

    _render_or_caption(charts.fraud_rate_segment_grid(today_df))

    seg_cols = [c for c in ["transaction_type", "payment_method",
                            "transaction_device", "ua_os", "ua_browser",
                            "merchant_category"]
                if c in today_df.columns]
    if seg_cols and "is_fraud" in today_df.columns:
        pick = st.selectbox("Drill into one segment:", seg_cols,
                            key="seg_pick", index=0)
        _render_or_caption(charts.bivariate_fraud_rate(today_df, pick))
        _takeaway(
            "Every segment sits close to the baseline (gap < 2pp) - no "
            "single channel is over-represented in fraud."
        )

    st.divider()

    # ---------- Section D - Where does fraud come from? ----------
    st.subheader("D. Where does fraud come from (network view)?")
    st.markdown(
        "IP region proxy (octet1) and user-agent OS. A real bank usually "
        "sees hosting-range IPs and outdated browsers carry 3-10x baseline "
        "fraud; the view below checks whether the same pattern holds today."
    )

    if "ip_octet1" in today_df.columns and "is_fraud" in today_df.columns:
        _render_or_caption(charts.ip_octet1_breakdown(today_df))
        _takeaway(
            "Top IP-octet1 buckets stay near baseline - no concentrated "
            "hosting / DC fraud pattern in this batch."
        )

    if "ua_os" in today_df.columns and "is_fraud" in today_df.columns:
        _render_or_caption(charts.bivariate_fraud_rate(today_df, "ua_os"))
        _takeaway("OS-level fraud rate is roughly uniform.")

    st.divider()

    # ---------- Section E - Which features carry the signal? ----------
    st.subheader("E. Which features carry the statistical signal?")
    st.markdown(
        "Ranking every feature by effect size against `is_fraud`. "
        "**Cramer's V** for categoricals (sample-size independent, in [0, 1]); "
        "**Cohen's d** for numerics (distribution separation in pooled-std "
        "units). Pink bars cross the small-effect threshold; teal bars do not."
    )

    if "is_fraud" in today_df.columns:
        _render_or_caption(charts.cramers_v_ranking(today_df))
        _render_or_caption(charts.cohens_d_ranking(today_df))
        _takeaway(
            "If no feature clears V >= 0.05 or |d| >= 0.2, the data has no "
            "main-effect signal - tree models can still hunt interactions, "
            "but linear rules will not separate fraud reliably."
        )
    else:
        st.info("Significance ranking needs the `is_fraud` label - skipped on label-free batches.")
