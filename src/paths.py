"""Project paths - single source of truth.

All scripts resolve directories from here so moving folders later is a one-file
change. Paths are project-relative; nothing depends on a specific user home.

Layout:
    data/raw/           input CSVs (transactions, customers, merchants)
    data/warehouse/     DuckDB file + parquet artifacts (acts as DWH)
    data/deploy_sample/ daily inference sample
    reports/            EDA + model evaluation outputs (PNG + JSON metadata)
    models/             serialized champion + baseline (joblib)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
DEPLOY_SAMPLE_DIR = DATA_DIR / "deploy_sample"

REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"

# Generated dashboard HTML lands in the project's own output/ tree.
DASHBOARD_OUT_DIR = ROOT / "output" / "dashboard"

DWH_PATH = WAREHOUSE_DIR / "fraud_dwh.duckdb"
DF_FULL_PARQUET = WAREHOUSE_DIR / "df_full.parquet"
CUSTOMER_STATS_PARQUET = WAREHOUSE_DIR / "customer_stats.parquet"

SPLITS_JSON = REPORTS_DIR / "splits.json"
M3_META_JSON = REPORTS_DIR / "m3_meta.json"
M4_META_JSON = REPORTS_DIR / "m4_meta.json"


def ensure_dirs():
    """Create all output directories if missing. Idempotent."""
    for d in (DATA_DIR, RAW_DIR, WAREHOUSE_DIR, DEPLOY_SAMPLE_DIR,
              REPORTS_DIR, MODELS_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
