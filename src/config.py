"""Paths, scope and assumptions."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / os.getenv("DATA_DIR", "data")
DB_PATH = DATA_DIR / "m5.duckdb"
LONG_PATH = DATA_DIR / "sales_long.parquet"
FEAT_PATH = DATA_DIR / "features.parquet"
REPORTS_DIR = ROOT / "reports"
EXPORTS_DIR = ROOT / "exports"
MODELS_DIR = ROOT / "models"

STATE = os.getenv("STATE", "CA")
CAT = os.getenv("CAT", "FOODS")

HORIZON = 28
LAST_DAY = 1941               # last day in sales_train_evaluation.csv
N_FOLDS = 3                   # rolling-origin backtests, each 28 days
TRAIN_START = 1000            # older history only feeds the lag/rolling features
SEED = 42

# Inventory policy assumptions (stated in README)
LEAD_TIME = 3                 # days from order to shelf
REVIEW_PERIOD = 7             # weekly ordering
SERVICE_Z = 1.645             # ~95% cycle service level
HOLDING_RATE_ANNUAL = 0.25    # holding cost = 25% of item price per year

for d in (REPORTS_DIR, EXPORTS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)
