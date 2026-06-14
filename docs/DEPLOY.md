# Deploy guide

How the trained model runs in production, what to monitor, when to retrain.

## 1. Daily flow

One pass per day, four stages. The end-to-end demo lives in `pipeline/`:

| Stage | Script                              | What it does                                                                     |
|-------|-------------------------------------|----------------------------------------------------------------------------------|
| ETL       | `pipeline/01_etl_to_dwh.py`     | Pull today's transactions into DuckDB `ml_today_raw`. In production this is a SQL pull from the data warehouse filtered on `transaction_date = CURRENT_DATE`. |
| Score     | `pipeline/02_score_batch.py`    | Load champion + per-customer stats, run `build_features` then `predict_proba`, map to tiers, write `pred_today` table + dated parquet. |
| Validate  | `pipeline/03_validate_metrics.py` | Join predictions with actual labels (lagged in production by the dispute window), compute daily PR-AUC / Brier / tier counts into `monitor_daily`, fire alert if PR-AUC drops more than 5pp from the M4 test baseline. |
| Dashboard | `pipeline/04_build_dashboard.py`| Render the monitoring HTML for the day.                                          |

Chain them with `python pipeline/run_daily.py`. A failing stage halts the
pipeline and returns a non-zero exit code so the scheduler can alert.

Bootstrap once with `python pipeline/00_prepare_sample.py` to reserve a
demo "today's batch" from the cleaned M1 mart.

## 2. Cron / scheduler

| Platform | Config                              |
|----------|-------------------------------------|
| Linux cron       | `schedule/cron_linux.sh` — wire into crontab e.g. `0 6 * * * /path/to/run_daily.sh` |
| Windows Task Sch | `schedule/task_scheduler_windows.txt` |
| Airflow          | One PythonOperator per stage; swap `subprocess.run` with `BashOperator` or import the stages directly. |

Migration to a real warehouse is a single change: edit `src/paths.py` so
`DWH_PATH` points at a BigQuery / Snowflake / Postgres connection string,
the rest of the SQL stays the same.

## 3. Inference entry points

| Entry point | Use case |
|-------------|----------|
| `python predict.py input.csv --out preds.csv` | One-off batch scoring; reads the persisted champion and per-customer stats; writes `transaction_id, predicted_proba, predicted_class, tier`. |
| `uvicorn api:app --port 8000` | Synchronous HTTP scoring with FastAPI. Endpoints: `/health`, `/predict_one`, `/predict_batch`, `/predict_csv`. OpenAPI docs at `/docs`. |

Input must already be M1-cleaned (`transaction_amount_corrected`, `ip_octet1`,
`ua_*`, `flag_*`, ...). The inference layer does not re-run cleaning.

## 4. Monitor & alert

Cron-daily on top of `monitor_daily_metrics` in the DuckDB warehouse. Each
rule fires a webhook (Slack / PagerDuty) — alerting should not depend on a
human refreshing a dashboard.

| # | Signal                              | Trigger                                                      | Response                                  |
|---|-------------------------------------|--------------------------------------------------------------|-------------------------------------------|
| 1 | PR-AUC, 7-day rolling               | drops > 5pp vs prior 30-day baseline                          | Investigate; freeze auto-promotion        |
| 2 | Brier score, 7-day rolling          | > baseline + 0.05                                             | Refit Platt / isotonic calibration        |
| 3 | PSI per top-5 feature               | > 0.2                                                         | Covariate shift — check upstream feed     |
| 4 | Tier-high volume                    | > 3× rolling 30-day median in one day                         | Real fraud spike OR model drift           |
| 5 | Observed fraud rate in one segment  | > 2× baseline for 3+ consecutive days                         | Open a case investigation                 |

## 5. Retraining playbook

| Cadence            | What                                                                   |
|--------------------|------------------------------------------------------------------------|
| Lightweight refresh| Append the new data, re-fit the champion with the same hyperparameters. Weekly cron. |
| Full retrain       | Re-tune the hyperparameter grid and re-evaluate the model ladder. Quarterly, or sooner if PR-AUC drops or PSI > 0.25. |
| Champion rollback  | If the retrained champion underperforms production by more than 2pp PR-AUC, keep the old champion. |

Worth-action gates stay consistent with M3:

- The tuned variant must beat the default by at least +1pp PR-AUC to ship.
- A new champion must beat the production champion by +1pp before swapping —
  avoid churn for negligible gain.

Audit trail:

- `models/champion_<date>.joblib` per retrain plus a `_latest` pointer.
- `reports/m3_meta_<date>.json` records hyperparameters and CV scores.
- `reports/retrain_log.csv` records each decision (triggered / skipped / rolled back).

## 6. Caveats

- The case dataset is 50/50 fraud — synthetic. Real fraud is 0.5–2%, so
  before exposing probabilities downstream you have to (a) re-derive the
  class ratio from the true population rate and (b) apply Platt or isotonic
  calibration. See M5 §II for the full diagnostic.
- `chosen_threshold` in `reports/m4_meta.json` assumes a placeholder cost
  matrix C(FN)/C(FP) = 10. Re-fit it against the business team's real cost
  matrix before going live.
