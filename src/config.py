"""Shared paths and constants for the Customer Voice Intelligence pipeline.

Two data modes, chosen automatically:
  real   - the course dataset is present at data/raw/client_customer_voice.xlsx (kept local, never committed).
           Results go to outputs/.
  sample - no course dataset: a synthetic stand-in is generated into data/sample/ (src/make_sample_data.py).
           Results go to outputs/sample/, so they never overwrite the real results.
Force a mode with the environment variable CVI_DATA=real or CVI_DATA=sample.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SAMPLE = ROOT / "data" / "sample"
REAL_FILE = RAW / "client_customer_voice.xlsx"
SAMPLE_FILE = SAMPLE / "sample_customer_voice.xlsx"

DATA_MODE = os.environ.get("CVI_DATA", "real" if REAL_FILE.exists() else "sample").lower()
if DATA_MODE not in ("real", "sample"):
    raise SystemExit(f"CVI_DATA must be 'real' or 'sample', got {DATA_MODE!r}")
if DATA_MODE == "real" and not REAL_FILE.exists():
    raise SystemExit(f"CVI_DATA=real but {REAL_FILE} is missing")

if DATA_MODE == "real":
    RAW_FILE = REAL_FILE
    STAGING = ROOT / "data" / "staging"
    PROCESSED = ROOT / "data" / "processed"
    WAREHOUSE_DB = ROOT / "warehouse" / "cvi_warehouse.db"
    OUT = ROOT / "outputs"
else:
    RAW_FILE = SAMPLE_FILE
    STAGING = SAMPLE / "staging"
    PROCESSED = SAMPLE / "processed"
    WAREHOUSE_DB = ROOT / "warehouse" / "cvi_warehouse_sample.db"
    OUT = ROOT / "outputs" / "sample"
CHARTS = OUT / "charts"
TABLES = OUT / "tables"
MODELS = OUT / "models"

RAW_SHEET = "Customer Voice"
TEMPLATE_FILE = RAW / "analysis_template.xlsx"  # course template; a blank equivalent is built if missing

RANDOM_STATE = 42
CV_FOLDS = 5

SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]
# Resolution-time bands (hours): s03 cuts with them, later stages report in this order
RESOLUTION_EDGES = [0, 6, 12, 24, float("inf")]
RESOLUTION_BANDS = ["<=6h", "6-12h", "12-24h", ">24h"]

# Expected schema: column -> (pandas kind, allowed values or (min, max) range)
SCHEMA = {
    "Feedback_ID": ("str", r"^FB-\d{5}$"),
    "Customer_ID": ("str", r"^C-\d{5}$"),
    "Region": ("str", {"North", "South", "East", "West", "Central"}),
    "Channel": ("str", {"App", "Web", "Marketplace", "Store"}),
    "Product_Category": ("str", {"Home", "Grocery", "Beauty", "Fashion", "Electronics"}),
    "Issue_Category": ("str", {"Pricing", "Product Availability", "Customer Support", "Refund Delay",
                               "App Experience", "Product Quality", "Delivery Delay", "Packaging"}),
    "Rating": ("int", (1, 5)),
    "Feedback_Text": ("str", None),
    "Reference_Sentiment": ("str", {"Positive", "Neutral", "Negative"}),
    "Customer_Revenue_INR": ("float", (0, None)),
    "Order_Count": ("int", (1, None)),
    "Repeat_Purchase_Flag": ("int", (0, 1)),
    "Resolution_Time_Hours": ("float", (0, None)),
    "CSAT_Score": ("float", (1, 5)),
    "Feedback_Source": ("str", {"Chat", "Survey", "Email", "Review", "Social"}),
}

SEGMENTS = ["Region", "Channel", "Product_Category", "Issue_Category", "Feedback_Source"]


def read_table(name, **kw):
    """Read one of the pipeline's output tables from outputs/tables/ (or outputs/sample/tables/)."""
    return pd.read_csv(TABLES / name, **kw)


def ensure_dirs():
    for p in (STAGING, PROCESSED, WAREHOUSE_DB.parent, CHARTS, TABLES, MODELS):
        p.mkdir(parents=True, exist_ok=True)
