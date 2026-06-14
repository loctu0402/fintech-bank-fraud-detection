"""Bootstrap helper: reserve the last day of raw transactions as a demo
'today's batch' in `data/deploy_sample/`. Run once when setting up the repo.

Production does not need this - the daily ETL pulls
`WHERE transaction_date = CURRENT_DATE` straight from the warehouse, already
joined to the customer and merchant dimensions.

For the demo we read the cleaned `df_full.parquet` (M1 output) so the sample
inherits the full schema the model expects, then slice to the last available
date.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import paths


def main():
    paths.ensure_dirs()
    if not paths.DF_FULL_PARQUET.exists():
        raise SystemExit(
            f"{paths.DF_FULL_PARQUET} not found. Run `python run_pipeline.py` first "
            "so M1 produces the cleaned mart."
        )

    df = pd.read_parquet(paths.DF_FULL_PARQUET)
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
    df = df.dropna(subset=["transaction_timestamp"])

    df["date"] = df["transaction_timestamp"].dt.date
    last_date = df["date"].max()
    today_batch = df[df["date"] == last_date].drop(columns=["date"]).reset_index(drop=True)

    out_csv = paths.DEPLOY_SAMPLE_DIR / "transactions_TODAY.csv"
    today_batch.to_csv(out_csv, index=False)
    print(f"[sample] reserved {len(today_batch):,} rows from {last_date} -> {out_csv}")
    print(f"[sample] schema: {len(today_batch.columns)} columns "
          f"(customer + merchant dims already joined)")


if __name__ == "__main__":
    main()
