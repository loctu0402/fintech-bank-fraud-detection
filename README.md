# Fintech Bank Fraud Detection — End-to-End ML Pipeline

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-modeling-F7931E?logo=scikitlearn&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-warehouse-FFF000?logo=duckdb&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-scoring%20API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)

> A production-shaped fraud-detection system that goes the whole distance — raw data → EDA → a calibrated model → a scoring API, a daily monitor, and a retrain trigger — instead of stopping at a model in a notebook.

## Why this project exists

Most machine-learning case projects end at a `.joblib` file and a handful of charts. A real fraud team cannot act on that. A model only earns its keep once there is a way to **score new transactions, watch the output, and decide when to retrain**.

So this project builds the *entire shape* a fraud model needs to be usable in practice — leakage-safe data splits, a disciplined model ladder, a calibrated decision layer, and the runtime around it — at the smallest scale that still proves the architecture works end-to-end.

It also does something most case projects avoid: when the data turns out to carry almost no separable signal, the project **says so plainly** and shows the discipline to stop short of faking performance. The deliverable here is *methodology and engineering*, not a leaderboard number.

## Highlights

- **Full lifecycle, not a notebook** — five milestones (M1–M5) from data understanding all the way to a production handoff.
- **Leakage-safe by construction** — a temporal train/validation/test split plus adversarial validation to prove the splits share one distribution and the model never sees the future.
- **A decision layer, not just a score** — the model returns a probability; four operational tiers turn that probability into an action (auto-approve → log → step-up auth → block).
- **Cost-aware and calibrated** — thresholds assume one missed fraud costs roughly 10× a false alarm; swap in the business's real cost numbers and the boundaries move accordingly.
- **Runs like production** — a FastAPI scoring endpoint, a daily ETL → score → validate → monitor pipeline, drift and retrain triggers, and a monitoring dashboard.
- **Honest about its limits** — every gap is documented with a one-line "what would close it," instead of overclaiming production performance.

## Contents

- [The problem](#the-problem)
- [What the project does](#what-the-project-does)
- [Architecture at a glance](#architecture-at-a-glance)
- [The dataset](#the-dataset)
- [The five milestones (M1–M5)](#the-five-milestones-m1m5)
- [Decision layer (four tiers)](#decision-layer-four-tiers)
- [Results and honest limitations](#results-and-honest-limitations)
- [Quickstart](#quickstart)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [How this was built](#how-this-was-built)

## The problem

Online transaction fraud is a **cost-asymmetric** problem. A missed fraud (false negative) costs real money, chargebacks, and trust; a false alarm (false positive) costs customer friction and a manual review. The two errors are not equal in value, so plain accuracy is the wrong yardstick — a model that flags nothing scores 99% accuracy on a 1%-fraud population and is worthless.

The project therefore optimizes for the **precision/recall trade-off** (PR-AUC as the primary metric) and a **cost-weighted decision threshold**, and it treats the model as one layer inside an operational fraud workflow rather than the whole answer.

## What the project does

It takes three raw tables (transactions, customers, merchants) and walks them through the complete arc a fraud model travels in a real team:

1. **Understand and clean the data** — profile every column, surface dirty-data traps (sign typos, missing demographics, an accounting-identity leakage risk), and log every assumption.
2. **Split safely** — carve train/validation/test by time so the model cannot peek at the future, then prove the splits behave like the same population.
3. **Model with discipline** — build feature recipes, fit a small ladder of models, and measure how much each extra step of complexity actually buys against a sanity baseline.
4. **Turn scores into decisions** — calibrate the probabilities and map them to four cost-aware action tiers, with the SQL a dashboard reads.
5. **Hand off to production** — wrap the model in a scoring endpoint, a daily monitor, alert rules, and a retrain trigger.

## Architecture at a glance

```
   Raw CSVs (3 files)    ->    DuckDB warehouse    ->    Champion model (joblib)
   200c x 100m x 100k          6 layered tables          + M3/M4 meta JSON
                                                                  |
                +-------------------+-------------------+----------+
                |                   |                   |
        predict.py CLI       api.py FastAPI       run_daily.py cron
        (batch inference)    (POST /score)        (ETL + score + monitor)
                                                          |
                            +-----------------------------+
                            |                             |
                  Streamlit dashboard            Presentation HTML
                  (live filter + drill)          (no-code, standalone)
```

The warehouse is layered (`stg / clean / mart / ml / pred / monitor`), so the same SQL contract would back a real cloud warehouse (BigQuery, Snowflake) and a BI tool (Power BI, Looker Studio) once the local DuckDB file is swapped out — no rewrite of the dashboard or the scorer.

## The dataset

A synthetic bank dataset: **200 customers, 100 merchants, and 100,000 transactions across 731 days (two years)**, with an `is_fraud` label on each transaction. The raw CSVs ship in `data/raw/`, so the whole pipeline reproduces from a clean clone.

Because the data is synthetic, two properties shape everything downstream and are stated up front rather than hidden:

- **Class balance is ~50/50 fraud**, far from a real bank's 0.5–2%.
- **The label carries little separable signal** — single-feature tests (Cramér's V, Cohen's d) find no feature that pulls the fraud rate apart at the main-effect level.

That is not a flaw to paper over; it is the central finding the methodology is built to surface. The pipeline is designed to behave correctly *because* the data is weak, not in spite of it.

## The five milestones (M1–M5)

| Phase | Goal | What it does, in plain terms |
|---|---|---|
| **M1** | Data understanding + preprocessing | Profile every column, fix dirty-data traps (typos, sign errors, missing demographics), and log every assumption. |
| **M2** | Prep + leakage audit + temporal split | Split train / val / test by time so the model never sees the future, and prove the splits behave like the same population (adversarial validation). |
| **M3** | Feature engineering + model ladder + sanity gate | Build feature recipes, fit a small family of models, and measure how much each extra modeling step actually buys versus the majority-class baseline. |
| **M4** | Evaluation + threshold + calibration | Turn raw scores into an ops-ready decision layer: a probability threshold, four action tiers, and the SQL the dashboard reads. |
| **M5** | Production handoff | Wrap the model in what a fraud team needs day one: a scoring endpoint, a daily monitor, alert rules, and a retrain trigger. |

## Decision layer (four tiers)

The model returns a probability; the operations team needs an action. These tiers assume one missed fraud is roughly ten times as costly as one false alarm — swap in the business's real cost numbers and the boundaries shift accordingly.

| Tier | Probability | Action |
|---|---|---|
| clear | < 0.30 | Auto-approve |
| low | 0.30 – 0.50 | Log + next-day batch review |
| medium | 0.50 – 0.70 | Step-up authentication (OTP / biometric) |
| high | ≥ 0.70 | Block + investigate |

## Results and honest limitations

On this synthetic dataset the champion is **Logistic Regression**, landing at a **PR-AUC of ~0.51 — essentially chance level**. That is the expected, correct outcome: a 20-config hyperparameter stress test moves the metric by ~0.01pp, which means the ceiling is **data entropy, not modeling choices**. The methodology is built to respect that:

- The model ladder includes a **sanity gate** that compares the champion against a coin-flip and the majority-class baseline; failing it escalates a "Data Unfit for ML" verdict rather than shipping a falsely confident model.
- M5 records that a **calibration step on real production data must run before any threshold is shipped**.

So the project deliberately stops short of claiming production performance and instead documents exactly what would close the gap on real data:

- Recalibrate probabilities against the real fraud prior (`CalibratedClassifierCV`).
- Promote dated prediction snapshots into a partitioned `fct_predictions` table with a retention policy.
- Add authentication to the scoring API and host it behind a real scheduler.

Each gap is listed with a one-line "what would close it," so the next round has a defined surface rather than a hidden assumption.

## Quickstart

About 3–5 minutes end-to-end on a modern laptop. Python 3.11 or 3.12 recommended.

```bash
git clone https://github.com/loctu0402/fintech-bank-fraud-detection.git
cd fintech-bank-fraud-detection

python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# Build the DuckDB warehouse + train + score + write reports
python run_pipeline.py
```

On Windows, set `PYTHONUTF8=1` before `run_pipeline.py` — some preprocessing prints contain non-ASCII characters (currency, statistical symbols) that crash the default `cp1252` console codec.

Then explore any of:

```bash
# Open the pre-executed analysis notebook in the repo root (Jupyter / VS Code)
#   fraud_analysis.ipynb  (an HTML export also lives in output/)

# Score a new batch of transactions (CSV in, CSV out)
python predict.py path/to/new_transactions.csv --out predictions.csv

# Daily production-style pipeline (ETL -> score -> validate -> dashboard)
python pipeline/run_daily.py

# Interactive monitoring dashboard
streamlit run pipeline/dashboard/streamlit/app.py

# Local scoring API (Swagger at /docs)
uvicorn api:app --host 127.0.0.1 --port 8000
```

## Tech stack

Python · scikit-learn · DuckDB · pandas · FastAPI · Streamlit · Plotly · jupytext.

DuckDB runs the layered warehouse in-process (no daemon, SQL straight over CSV/Parquet); scikit-learn handles the model ladder and calibration; FastAPI serves single-transaction scoring; Streamlit and a standalone Plotly HTML deck cover monitoring.

## Repository layout

```
fintech-bank-fraud-detection/
├── README.md
├── run_pipeline.py            # one-shot: build warehouse + train + score + reports
├── api.py                     # FastAPI scoring service (POST /score, Swagger at /docs)
├── predict.py                 # batch inference CLI (CSV in -> CSV out)
├── fraud_analysis.ipynb       # combined M1->M5 notebook, pre-executed
├── requirements.txt
├── data/
│   └── raw/                   # the 3 source CSVs (committed; warehouse is rebuilt)
├── notebooks/                 # 01_eda -> 05_deliver jupytext source (paired to the .ipynb)
├── src/                       # features, io_utils, paths, triage, viz
├── pipeline/                  # 00..05 daily ETL stages + run_daily.py + dashboard/
│   └── dashboard/             # presentation HTML deck + Streamlit app + shared theme
├── models/                    # trained baseline + champion .joblib (tiny, committed)
├── reports/                   # EDA charts, significance tables, model meta JSON
├── schedule/                  # cron (Linux) + Task Scheduler (Windows) templates
├── docs/                      # design & decisions, deploy guides, disclaimer log
├── references/                # tech-stack decisions
└── output/                    # pre-rendered notebook + presentation + guide HTML
```

A fuller walk-through of the reasoning lives in [`docs/case-plan.md`](docs/case-plan.md) (design and decisions), with deployment notes in [`docs/DEPLOY.md`](docs/DEPLOY.md) and [`docs/DEPLOY-API.md`](docs/DEPLOY-API.md).

## How this was built

The pipeline design is mine and can be walked through end-to-end: the layered DuckDB warehouse, the M1–M5 plan, the model ladder and stress test, the four-tier threshold cuts, the Logistic-Regression-vs-LightGBM call, and every data-quality and calibration decision. AI coding assistance sped up the boilerplate (sklearn pipelines, DuckDB SQL, the FastAPI shell), so the time went into methodology and the write-up rather than typing.

Author: Loc Tu
