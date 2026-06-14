# %% [markdown]
# # M5 - Executive summary + production handoff
#
# Reads the cached outputs from M1–M4 and writes the shipping summary: the
# findings, what is in the package, how the model runs in production, and the
# monitor rules. No new modelling.

# %% [markdown]
# ## I. Setup

# %%
import json
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path("..").resolve()))
from src import paths

with open(paths.M3_META_JSON, encoding="utf-8") as f:
    m3 = json.load(f)
with open(paths.M4_META_JSON, encoding="utf-8") as f:
    m4 = json.load(f)
with open(paths.SPLITS_JSON, encoding="utf-8") as f:
    splits = json.load(f)

con = duckdb.connect(str(paths.DWH_PATH), read_only=True)
n_mart = con.execute("SELECT COUNT(*) FROM mart_df_full").fetchone()[0]
con.close()

champion_label = f"{m3['champion_name']}{' (tuned)' if m3['is_tuned'] else ' (default)'}"

# %% [markdown]
# ## II. Executive summary
#
# Single read-out of what M1–M4 produced.

# %%
print(f"Champion              : {champion_label}")
print(f"Test PR-AUC           : {m4['test_metrics']['pr_auc']:.4f}")
print(f"Test ROC-AUC          : {m4['test_metrics']['roc_auc']:.4f}")
print(f"Test Brier            : {m4['test_metrics']['brier']:.4f}")
print(f"Sanity vs majority    : {m3['sanity_status']} "
      f"(champion acc {m3['test_metrics']['accuracy']:.4f} vs majority {m3['naive_baselines']['majority_acc']:.4f})")
print(f"Stress test spread    : {m3['stress_spread_pp']:.2f}pp across 20 configurations")
print(f"Adversarial AUC       : {splits['adversarial_auc']:.4f} (train vs test exchangeable)")
print(f"Cost-optimal threshold: {m4['chosen_threshold']} "
      f"(assumed C(FN)/C(FP) = {m4['cost_assumption']['ratio']:.0f})")
print(f"Mart size             : {n_mart:,} rows")

# %% [markdown]
# ### Headline findings
#
# | # | Layer | Finding |
# |---|-------|---------|
# | 1 | Data    | 100k transactions, 200 fixed customers, fraud rate 50.1%. Real fraud is 0.5–2% - the 50/50 ratio looks synthetic/over-sampled. |
# | 2 | Signal  | M1 bivariate found 0/14 features with Cramer's V ≥ 0.05; numeric Cohen's d ≈ 0 across the board. No single feature separates fraud from non-fraud. |
# | 3 | Pattern | Five IP / location / device fraud-cluster checks all returned empty. No identifiable fraud cluster. |
# | 4 | Quality | `account_balance_after = before ± amount` holds 99.9% → dropped as a deterministic linear combo (multicollinearity, not leakage). |
# | 5 | Model   | Effort ladder: scaler, engineered FE, and tuning together moved val PR-AUC by less than 1pp from the simplest baseline. The model space is flat. |
# | 6 | Sanity  | Champion accuracy lost to the majority-class baseline on test. Verdict: data is not fit for ML in its current form. |
# | 7 | Verdict | Ship the diagnostic and the pipeline. **Do not ship the score** until the data layer is fixed. |

# %% [markdown]
# ### Three things the next round must fix
#
# | # | What | Why it matters |
# |---|------|----------------|
# | 1 | Re-derive the fraud label from a real operational source (chargebacks, dispute outcomes, SOC verdicts). | A 50/50 label on 100k rows behaves like a coin flip. Real fraud labels are sparse and carry actual signal. |
# | 2 | Add velocity features (rolling 1h / 24h / 7d transaction counts + sums per customer), an IP reputation feed, and a device-fingerprint history. | These are the first-line industry signals for fraud and none of them are in the current schema. |
# | 3 | Bring back the time-of-day on `transaction_timestamp` (the dataset is date-only) and re-derive the class ratio from the true population rate. | Fraud concentrates in night hours; the dataset can't model that. The 50/50 sample over-states the positive class. |

# %% [markdown]
# ## III. Model package manifest
#
# All paths are repo-relative. Nothing depends on a user-specific filesystem.
#
# | Path | Purpose |
# |------|---------|
# | `notebooks/01_eda.py`                  | M1 EDA + preprocessing + bivariate analysis |
# | `notebooks/02_prep.py`                 | M2 mart load + leakage audit + temporal split |
# | `notebooks/03_model.py`                | M3 features + model ladder + effort ladder + tune + stress test |
# | `notebooks/04_eval.py`                 | M4 PR / ROC / calibration / threshold sweep / 4-tier triage / monitor SQL |
# | `notebooks/05_deliver.py`              | M5 executive summary + production handoff (this notebook) |
# | `src/features.py`                      | Shared feature engineering (training + inference) |
# | `src/triage.py`                        | 4-tier mapping (clear / low / medium / high) |
# | `src/paths.py`                         | Project path constants |
# | `src/io_utils.py`                      | Dated artifact naming + `_latest` pointer helpers |
# | `src/viz.py`                           | Plotly chart helpers |
# | `data/raw/`                            | Input CSVs - customers, merchants, transactions |
# | `data/warehouse/fraud_dwh.duckdb`      | DuckDB warehouse - mart, splits, predictions, monitor tables |
# | `data/warehouse/df_full.parquet`       | M1 cleaned mart |
# | `data/warehouse/customer_stats.parquet`| Per-customer mean / std / count (used at inference) |
# | `data/deploy_sample/`                  | One-day demo batch for the daily pipeline |
# | `reports/m3_meta.json, m4_meta.json, splits.json` | Reproducibility metadata |
# | `reports/*.png`                        | PR / ROC / calibration / threshold sweep / feature importance charts |
# | `models/champion_*.joblib`             | Production champion |
# | `models/baseline_lr.joblib`            | Logistic-regression baseline (sanity reference) |
# | `run_pipeline.py`                      | One-shot: raw CSVs → trained champion + reports |
# | `predict.py`                           | CLI batch inference (`python predict.py input.csv --out preds.csv`) |
# | `api.py`                               | FastAPI HTTP wrapper (`/health`, `/predict_one`, `/predict_batch`, `/predict_csv`) |
# | `pipeline/`                            | Daily-batch orchestration scripts (ETL → score → validate → dashboard) |
# | `docs/DEPLOY.md`                       | Deploy flow + monitor + retraining playbook |
# | `docs/case-plan.md, disclaimers.md`    | Case plan + scope disclaimers |

# %% [markdown]
# ## IV. Daily production flow
#
# One pass per day:
#
# 1. Land today's transactions into `data/raw/` (or stream them in).
# 2. Run M1 preprocessing on the new rows - same cleaning steps as
#    `notebooks/01_eda.py`.
# 3. Call `build_features(df, customer_means, customer_stds, customer_counts)`
#    from `src/features.py` using the persisted per-customer stats.
# 4. `champion.predict_proba(X)[:, 1]` to score.
# 5. `to_tier(p)` from `src/triage.py` to bucket each row into
#    `clear / low / medium / high`.
# 6. Write predictions back to the warehouse (`pred_<date>` table); the
#    monitor views aggregate automatically.
#
# `predict.py` packages steps 3–6 as a CLI. `api.py` packages them as an HTTP
# endpoint for synchronous scoring. The end-to-end demo lives in `pipeline/`:
# `run_daily.py` chains `01_etl_to_dwh.py → 02_score_batch.py →
# 03_validate_metrics.py → 04_build_dashboard.py`.
#
# Cron / Airflow schedule and the walk-forward retraining cadence are in
# `docs/DEPLOY.md`.

# %% [markdown]
# ## V. Monitor alert rules
#
# Cron-daily checks on top of `monitor_daily_metrics`. Each rule fires a Slack
# or PagerDuty webhook - alert routing should not depend on a human
# refreshing a dashboard.
#
# | # | Signal                              | Trigger                                                | Response                                  |
# |---|-------------------------------------|--------------------------------------------------------|-------------------------------------------|
# | 1 | PR-AUC, 7-day rolling               | drops > 5pp vs prior 30-day baseline                   | Investigate; freeze auto-promotion        |
# | 2 | Brier score, 7-day rolling          | > baseline + 0.05                                      | Refit Platt / isotonic calibration        |
# | 3 | PSI per top-5 feature               | > 0.2                                                  | Covariate shift; check upstream feed      |
# | 4 | Tier-high volume                    | > 3× rolling 30-day median in one day                  | Real fraud spike OR model drift           |
# | 5 | Observed fraud rate in one segment  | > 2× baseline for 3+ consecutive days                  | Open a case investigation                 |

# %% [markdown]
# ## VI. Disclaimers
#
# - All assumptions and limitations sit in the per-stage Disclaimers sections
#   (M1 §XIV, M2 §VIII, M3 §X, M4 §X). M5 surfaces only the production view.
# - The Data-Unfit-for-ML verdict is conditional on the current schema and
#   label definition. Once the three items in Section II are addressed, rerun
#   the pipeline end-to-end before any production decision.
