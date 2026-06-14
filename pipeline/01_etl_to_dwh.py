"""Stage 1 - daily ETL. Pull today's batch CSV, parse, write into the warehouse.

In production this is one SQL pull from BigQuery / Snowflake / Postgres filtered
on `transaction_date = CURRENT_DATE`. Here we read the demo one-day slice from
`data/deploy_sample/transactions_TODAY.csv`.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import paths
from src.io_utils import RUN_DATE, dated_path, latest_copy


def main(today_csv: str | None = None):
    paths.ensure_dirs()
    today_csv = Path(today_csv) if today_csv else paths.DEPLOY_SAMPLE_DIR / "transactions_TODAY.csv"
    if not today_csv.exists():
        print(f"[etl] {today_csv} not found - run pipeline/00_prepare_sample.py first")
        return

    print(f"[etl] reading today's batch from {today_csv}")
    df = pd.read_csv(today_csv)
    print(f"[etl]   {len(df):,} rows")

    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
    n_nat = df["transaction_timestamp"].isna().sum()
    if n_nat:
        print(f"[etl]   dropped {n_nat} NaT rows")
        df = df.dropna(subset=["transaction_timestamp"])

    parquet_dated = dated_path("ml_today_raw", "parquet", paths.DEPLOY_SAMPLE_DIR)
    df.to_parquet(parquet_dated, index=False)
    latest_copy(parquet_dated)
    print(f"[etl] wrote {parquet_dated} (+ _latest pointer)")

    if not paths.DWH_PATH.exists():
        print(f"[etl] WARNING: {paths.DWH_PATH} not found - DWH not built; skipping DuckDB write")
        return

    con = duckdb.connect(str(paths.DWH_PATH))
    con.register("df_today", df)
    con.execute("CREATE OR REPLACE TABLE ml_today_raw AS SELECT * FROM df_today")
    n = con.execute("SELECT COUNT(*) FROM ml_today_raw").fetchone()[0]
    con.close()
    print(f"[etl] DuckDB table ml_today_raw updated ({n:,} rows)")
    print(f"[etl] DONE (run_date={RUN_DATE})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
