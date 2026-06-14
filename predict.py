"""Score transactions with the trained champion.

Usage:
    python predict.py <input.csv> [--out <output.csv>]

The input CSV must already be cleaned by the M1 pipeline (columns like
`transaction_amount_corrected`, `ip_octet1`, `ua_os`, `flag_*`, ...). Inference
does not re-run the M1 cleaning step - upstream is responsible for shape.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import paths
from src.features import build_features
from src.io_utils import load_threshold
from src.triage import to_tier


def load_artifacts():
    if not paths.M3_META_JSON.exists():
        sys.exit(f"{paths.M3_META_JSON} missing. Run 'python run_pipeline.py' first.")
    with open(paths.M3_META_JSON, encoding="utf-8") as f:
        meta = json.load(f)

    name = meta["champion_name"]
    suffix = "_tuned" if meta["is_tuned"] else ""
    model_path = paths.MODELS_DIR / f"champion_{name.lower()}{suffix}.joblib"
    if not model_path.exists():
        sys.exit(f"{model_path} missing. Run 'python run_pipeline.py' first.")
    model = joblib.load(model_path)

    cu_means = cu_stds = cu_counts = None
    if paths.CUSTOMER_STATS_PARQUET.exists():
        stats = pd.read_parquet(paths.CUSTOMER_STATS_PARQUET)
        cu_means = stats.set_index("customer_id")["mean_amount"]
        cu_stds = stats.set_index("customer_id")["std_amount"].replace(0, 1).fillna(1)
        cu_counts = stats.set_index("customer_id")["txn_count"].astype("int64")

    return model, meta, cu_means, cu_stds, cu_counts, load_threshold(paths.M4_META_JSON)


def main():
    parser = argparse.ArgumentParser(description="Score transactions with the champion fraud model.")
    parser.add_argument("input", help="CSV (already cleaned per M1 preprocessing)")
    parser.add_argument("--out", default="predictions.csv", help="Output CSV path")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        sys.exit(f"Input file {in_path} not found")

    model, meta, cu_means, cu_stds, cu_counts, threshold = load_artifacts()
    print(f"Champion: {meta['champion_name']}{' (tuned)' if meta['is_tuned'] else ''} | threshold = {threshold}")

    df = pd.read_csv(in_path)
    print(f"Loaded {in_path}: {len(df):,} rows")

    df_f, _, _, _ = build_features(df, cu_means, cu_stds, cu_counts)
    features = meta["features_num"] + meta["features_cat"]
    missing = [c for c in features if c not in df_f.columns]
    if missing:
        sys.exit(f"Missing columns (input not M1-cleaned?): {missing}")

    proba = model.predict_proba(df_f[features])[:, 1]
    out = pd.DataFrame({
        "transaction_id": df.get("transaction_id", range(len(df))),
        "predicted_proba": proba.round(4),
        "predicted_class": (proba >= threshold).astype(int),
        "tier": [to_tier(p) for p in proba],
    })
    out_path = Path(args.out)
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")
    print(out["tier"].value_counts().rename_axis("tier").to_frame("n"))


if __name__ == "__main__":
    main()
