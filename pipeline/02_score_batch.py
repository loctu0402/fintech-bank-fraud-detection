"""Stage 2 - score today's batch. Load champion, build features, score, persist.
"""
import json
import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import paths
from src.features import build_features
from src.io_utils import RUN_DATE, dated_path, latest_copy, latest_or_dated, load_threshold
from src.triage import to_tier


def _coerce_for_sklearn(df, num_cols, cat_cols):
    """Make a frame safe for sklearn imputers - numeric → float, categorical → object."""
    X = df.replace({pd.NA: np.nan})
    for c in num_cols:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype(object).where(X[c].notna(), "")
    return X


def main():
    if not paths.DWH_PATH.exists():
        print(f"[score] {paths.DWH_PATH} not found - run M1-M3 first")
        return

    con = duckdb.connect(str(paths.DWH_PATH))
    df_today = con.execute("SELECT * FROM ml_today_raw").fetchdf()
    print(f"[score] loaded {len(df_today):,} rows from ml_today_raw")

    with open(paths.M3_META_JSON, encoding="utf-8") as f:
        meta = json.load(f)
    name = meta["champion_name"].lower()
    suffix = "_tuned" if meta.get("is_tuned") else ""

    try:
        model_path = latest_or_dated(f"champion_{name}{suffix}", "joblib", paths.MODELS_DIR)
    except FileNotFoundError:
        model_path = paths.MODELS_DIR / f"champion_{name}{suffix}.joblib"
        if not model_path.exists():
            print(f"[score] champion model not found in {paths.MODELS_DIR}")
            return
    model = joblib.load(model_path)
    print(f"[score] loaded {model_path}")

    cu_means = cu_stds = cu_counts = None
    if paths.CUSTOMER_STATS_PARQUET.exists():
        stats = pd.read_parquet(paths.CUSTOMER_STATS_PARQUET)
        cu_means = stats.set_index("customer_id")["mean_amount"]
        cu_stds = stats.set_index("customer_id")["std_amount"].replace(0, 1).fillna(1)
        cu_counts = stats.set_index("customer_id")["txn_count"].astype("int64")

    df_feat, *_ = build_features(df_today, cu_means, cu_stds, cu_counts)
    features = meta["features_num"] + meta["features_cat"]
    missing = [c for c in features if c not in df_feat.columns]
    if missing:
        print(f"[score] WARNING: missing features {missing} - filled with NaN")
        for c in missing:
            df_feat[c] = pd.NA

    X = _coerce_for_sklearn(df_feat[features].copy(), meta["features_num"], meta["features_cat"])

    threshold = load_threshold(paths.M4_META_JSON)
    print(f"[score] using threshold = {threshold}")

    proba = model.predict_proba(X)[:, 1]
    pred_df = pd.DataFrame({
        "transaction_id": df_today["transaction_id"].astype(str).values,
        "customer_id": df_today["customer_id"].astype(str).values,
        "transaction_timestamp": df_today["transaction_timestamp"].values,
        "transaction_amount_corrected": df_today["transaction_amount_corrected"].values,
        "y_pred_proba": proba.round(4),
        "y_pred_class": (proba >= threshold).astype(int),
        "tier": [to_tier(p) for p in proba],
    })

    parquet_dated = dated_path("pred_today", "parquet", paths.REPORTS_DIR)
    pred_df.to_parquet(parquet_dated, index=False)
    latest_copy(parquet_dated)

    con.register("pred_df", pred_df)
    con.execute("CREATE OR REPLACE TABLE pred_today AS SELECT * FROM pred_df")
    counts = pred_df["tier"].value_counts().to_dict()
    con.close()

    print(f"[score] scored {len(pred_df):,} rows | tier counts: {counts}")
    print(f"[score] DuckDB table pred_today updated; parquet at {parquet_dated}")
    print(f"[score] DONE (run_date={RUN_DATE})")


if __name__ == "__main__":
    main()
