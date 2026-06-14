"""Daily orchestrator. Chains the four stages, prints timing, fails fast.

Production migration path:
- DuckDB -> BigQuery / Snowflake (swap the connection in `src/paths.py`).
- cron -> Airflow DAG (one PythonOperator per stage).
- Stdout -> email or Slack via your notification utility.
"""
import subprocess
import sys
import time
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent

STAGES = [
    ("01_etl_to_dwh.py",       "ETL - raw CSV into ml_today_raw"),
    ("02_score_batch.py",      "SCORE - champion produces pred_today (proba, class, tier)"),
    ("03_validate_metrics.py", "VALIDATE - predictions vs actual into monitor_daily"),
    ("04_build_dashboard.py",  "DASHBOARD - render HTML"),
]


def main():
    print(f"=== Daily pipeline run @ {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    total_t0 = time.time()
    for script, desc in STAGES:
        t0 = time.time()
        print(f"\n>> {desc}")
        result = subprocess.run([sys.executable, str(PIPELINE / script)])
        elapsed = time.time() - t0
        if result.returncode != 0:
            print(f"\n[FAIL] {script} exit {result.returncode} (after {elapsed:.1f}s) - aborting pipeline")
            sys.exit(result.returncode)
        print(f"   done in {elapsed:.1f}s")
    print(f"\n=== Pipeline SUCCESS - total {time.time() - total_t0:.1f}s ===")


if __name__ == "__main__":
    main()
