#!/usr/bin/env bash
# Daily fraud detection pipeline - cron schedule example.
# Add to crontab via: crontab -e
#
# Run every day at 02:00 AM (after upstream DWH refresh):
#   0 2 * * * cd /path/to/fintech-bank-fraud-detection && /path/to/.venv/bin/python pipeline/run_daily.py >> logs/daily.log 2>&1
#
# Run hourly (if needed):
#   0 * * * * cd /path/to/fintech-bank-fraud-detection && /path/to/.venv/bin/python pipeline/run_daily.py >> logs/hourly.log 2>&1

set -euo pipefail
cd "$(dirname "$0")/.."

# Ensure venv activated (adjust path)
source .venv/bin/activate 2>/dev/null || true

mkdir -p logs
python pipeline/run_daily.py 2>&1 | tee -a logs/run_$(date +%Y-%m-%d).log
