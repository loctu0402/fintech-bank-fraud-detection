# %% [markdown]
# # M2 - Data prep, leakage audit, temporal split
#
# Take the `df_full.parquet` from M1, persist it into a DuckDB warehouse file,
# split into train / val / test by time, and confirm there is no leakage or
# distribution drift between the splits before sending downstream to M3.
#
# Why DuckDB. One `.duckdb` file carries the whole pipeline - mart, splits,
# predictions, monitor tables. An analyst opens DBeaver and queries directly.
# In production we swap the connection string for BigQuery / Snowflake and the
# SQL stays the same.

# %% [markdown]
# ## I. Setup

# %%
import json
import os
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path("..").resolve()))
from src import paths

warnings.filterwarnings("ignore")
paths.ensure_dirs()

if paths.DWH_PATH.exists():
    os.remove(paths.DWH_PATH)
con = duckdb.connect(str(paths.DWH_PATH))
print(f"DuckDB warehouse: {paths.DWH_PATH}")

# %% [markdown]
# ## II. Load mart from M1

# %%
con.execute(
    "CREATE OR REPLACE TABLE mart_df_full AS SELECT * FROM read_parquet(?)",
    [str(paths.DF_FULL_PARQUET)],
)
n_rows = con.execute("SELECT COUNT(*) FROM mart_df_full").fetchone()[0]
n_cols = con.execute("SELECT COUNT(*) FROM (DESCRIBE mart_df_full)").fetchone()[0]
print(f"mart_df_full: {n_rows:,} rows × {n_cols} cols")

print(
    con.execute("""
        SELECT MIN(transaction_timestamp) AS d_min,
               MAX(transaction_timestamp) AS d_max,
               DATEDIFF('day', MIN(transaction_timestamp), MAX(transaction_timestamp)) AS span_days
        FROM mart_df_full
    """).fetchdf()
)

# %% [markdown]
# ## III. Plan for M2
#
# - **70/15/15 temporal split**, no shuffle. Production scores future transactions
#   from past history, so the test set must sit later in time than train. A random
#   shuffle would let the model "see future" and inflate PR-AUC.
# - **Leakage audit** - five suspect columns from M1 reviewed in a short table.
# - **Adversarial validation** - train a classifier to separate train from test.
#   If it succeeds, the two are not exchangeable and there is covariate drift.
# - Output: three tables `ml_train`, `ml_val`, `ml_test` in the same DuckDB file
#   plus `splits.json` recording the cutoff dates.

# %% [markdown]
# ## IV. Temporal split

# %%
cutoffs = con.execute("""
    SELECT quantile_cont(transaction_timestamp, 0.70) AS train_end,
           quantile_cont(transaction_timestamp, 0.85) AS val_end
    FROM mart_df_full
""").fetchone()
train_end_s = pd.to_datetime(cutoffs[0]).strftime("%Y-%m-%d")
val_end_s = pd.to_datetime(cutoffs[1]).strftime("%Y-%m-%d")
print(f"Cutoff train_end : {train_end_s}")
print(f"Cutoff val_end   : {val_end_s}")

con.execute(
    "CREATE OR REPLACE TABLE ml_train AS SELECT * FROM mart_df_full WHERE transaction_timestamp < ?",
    [train_end_s],
)
con.execute(
    "CREATE OR REPLACE TABLE ml_val AS SELECT * FROM mart_df_full "
    "WHERE transaction_timestamp >= ? AND transaction_timestamp < ?",
    [train_end_s, val_end_s],
)
con.execute(
    "CREATE OR REPLACE TABLE ml_test AS SELECT * FROM mart_df_full WHERE transaction_timestamp >= ?",
    [val_end_s],
)

split_summary = con.execute("""
    SELECT 'train' AS split, COUNT(*) AS n, AVG(is_fraud) AS fraud_rate FROM ml_train UNION ALL
    SELECT 'val'         , COUNT(*)         , AVG(is_fraud)              FROM ml_val   UNION ALL
    SELECT 'test'        , COUNT(*)         , AVG(is_fraud)              FROM ml_test
""").fetchdf()
split_summary["fraud_rate"] = (split_summary["fraud_rate"] * 100).round(2).astype(str) + "%"
print("\n[Split summary]")
print(split_summary.to_string(index=False))

total = sum(
    con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    for t in ("ml_train", "ml_val", "ml_test")
)
if total != n_rows:
    raise ValueError(f"Split total {total} != mart {n_rows}")
print(f"\n[OK] Splits sum to mart total ({n_rows:,} rows)")

# %% [markdown]
# ## V. Leakage audit
#
# Five suspect columns from M1. Most were already handled there; this is the
# formal checklist for the reader.

# %%
audit_rows = [
    {"column": "account_balance_after",
     "risk": "Deterministic linear combo of before + amount (identity holds 99.9%)",
     "verdict": "DROP raw; derive balance_pct_change = amount / before"},
    {"column": "account_balance_after_corrected",
     "risk": "Same issue as the raw `_after` column (after the sign-typo fix)",
     "verdict": "DROP raw; use the derived column"},
    {"column": "transaction_id",
     "risk": "Identifier (100k unique = one row per ID); no generalizable signal",
     "verdict": "DROP; never enters the model"},
    {"column": "ip_address",
     "risk": "100k unique - tree models could memorize a 1-1 IP → is_fraud map",
     "verdict": "DROP raw; keep ip_octet1 (222 unique) as region proxy"},
    {"column": "user_agent_raw",
     "risk": "78k unique - same memorization risk",
     "verdict": "DROP raw; keep ua_os / ua_browser / ua_is_mobile_or_tablet"},
]
audit_df = pd.DataFrame(audit_rows)
print("[Leakage audit]")
print(audit_df.to_string(index=False))

# %% [markdown]
# ## VI. Adversarial validation
#
# Mix train and test, label rows by source, train a binary classifier. If
# ROC-AUC ≥ 0.7 the two splits are distinguishable, i.e. there is covariate
# drift. Around 0.5 means the splits are exchangeable.

# %%
ADV_SAMPLE_N = 50_000
adv_train = con.execute(f"SELECT * FROM ml_train USING SAMPLE {ADV_SAMPLE_N} ROWS").fetchdf()
adv_test = con.execute(f"SELECT * FROM ml_test USING SAMPLE {ADV_SAMPLE_N} ROWS").fetchdf()
adv_train["from_test"] = 0
adv_test["from_test"] = 1
adv_all = pd.concat([adv_train, adv_test], ignore_index=True)

adv_num = ["transaction_amount_corrected", "account_balance_before", "account_age", "demo_age"]
adv_cat = ["transaction_type", "payment_method", "transaction_device", "merchant_category", "ip_octet1"]
adv_num = [c for c in adv_num if c in adv_all.columns]
adv_cat = [c for c in adv_cat if c in adv_all.columns]

X_num = adv_all[adv_num].fillna(0).values
X_cat = OneHotEncoder(handle_unknown="ignore", max_categories=50, sparse_output=False) \
    .fit_transform(adv_all[adv_cat].astype(str).fillna("missing"))
X = np.hstack([X_num, X_cat])
y = adv_all["from_test"].values

adv_clf = RandomForestClassifier(n_estimators=100, max_depth=8, n_jobs=-1, random_state=42)
adv_score = cross_val_score(
    adv_clf, X, y,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring="roc_auc", n_jobs=-1,
)
adv_auc = float(adv_score.mean())
print(f"\n[Adversarial validation] ROC-AUC train-vs-test = {adv_auc:.4f} (3-fold CV)")
if adv_auc > 0.7:
    print("[!] Material covariate shift - investigate which features drift over time")
elif adv_auc > 0.6:
    print("[~] Mild shift - acceptable, note in disclaimer")
else:
    print("[OK] Splits are exchangeable")

# %% [markdown]
# ## VII. Persist splits metadata

# %%
splits_meta = {
    "train_end": train_end_s,
    "val_end": val_end_s,
    "n_train": int(con.execute("SELECT COUNT(*) FROM ml_train").fetchone()[0]),
    "n_val": int(con.execute("SELECT COUNT(*) FROM ml_val").fetchone()[0]),
    "n_test": int(con.execute("SELECT COUNT(*) FROM ml_test").fetchone()[0]),
    "adversarial_auc": round(adv_auc, 4),
    "leakage_audit": audit_rows,
}
with open(paths.SPLITS_JSON, "w", encoding="utf-8") as f:
    json.dump(splits_meta, f, ensure_ascii=False, indent=2)
print(f"\nSplits metadata -> {paths.SPLITS_JSON}")

print(f"\n[DuckDB tables in {paths.DWH_PATH}]")
print(con.execute("SHOW TABLES").fetchdf().to_string(index=False))

con.close()

# %% [markdown]
# ## VIII. Disclaimers
#
# - The 70/15/15 temporal split assumes no strong seasonality. Production should
#   move to walk-forward retraining (see `docs/DEPLOY.md`).
# - Adversarial validation runs on nine representative features, not the full
#   feature space - fine as a smoke test, not as a full drift monitor.
# - `splits.json` records the cutoff dates so the splits are reproducible by
#   re-querying DuckDB with the same predicates.
