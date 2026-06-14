"""Fintech bank fraud detection - one-shot pipeline runner.

Runs M1 -> M5 end-to-end from raw CSVs to trained champion + DWH file + reports.

Usage (from project root or anywhere - the script self-locates):
    python run_pipeline.py
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import paths

paths.ensure_dirs()

# Force UTF-8 in subprocess stdio so Windows cp1252 does not choke on Vietnamese.
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

REQUIRED_RAW = ["customers.csv", "merchants.csv", "transactions.csv"]
missing = [f for f in REQUIRED_RAW if not (paths.RAW_DIR / f).exists()]
if missing:
    print(f"[ERROR] Missing raw data: {missing}")
    print(f"        Expected location: {paths.RAW_DIR}")
    sys.exit(1)

print(f"[INFO] Project root : {paths.ROOT}")
print(f"[INFO] Raw data     : {paths.RAW_DIR}")
print(f"[INFO] Warehouse    : {paths.WAREHOUSE_DIR}")
print(f"[INFO] Reports      : {paths.REPORTS_DIR}")
print(f"[INFO] Models       : {paths.MODELS_DIR}")

STAGES = [
    ("M1 EDA", "01_eda.py"),
    ("M2 Prep + Split", "02_prep.py"),
    ("M3 Model + Tune", "03_model.py"),
    ("M4 Eval + Monitor", "04_eval.py"),
    ("M5 Deliver", "05_deliver.py"),
]

NOTEBOOKS = paths.ROOT / "notebooks"
for label, script in STAGES:
    path = NOTEBOOKS / script
    if not path.exists():
        print(f"\n--- SKIP {label}: {path} not found")
        continue
    print(f"\n--- {label} ({script}) ---")
    result = subprocess.run([sys.executable, str(path)], cwd=str(NOTEBOOKS), env=ENV)
    if result.returncode != 0:
        sys.exit(f"{label} failed (exit {result.returncode}). Pipeline stopped.")

print("\n--- Pipeline complete ---")
print(f"  Warehouse  : {paths.DWH_PATH}")
print(f"  Models     : {paths.MODELS_DIR} (champion_*.joblib)")
print(f"  Reports    : {paths.REPORTS_DIR}/*.png + *.json")
print("\nRun 'python predict.py <input.csv>' to score new data.")
