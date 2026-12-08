"""Shared paths and constants for the Customer Voice Intelligence pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
STAGING = ROOT / "data" / "staging"
PROCESSED = ROOT / "data" / "processed"
WAREHOUSE_DB = ROOT / "warehouse" / "cvi_warehouse.db"
OUT = ROOT / "outputs"
CHARTS = OUT / "charts"
TABLES = OUT / "tables"
MODELS = OUT / "models"

RAW_FILE = RAW / "client_customer_voice.xlsx"
RAW_SHEET = "Customer Voice"
TEMPLATE_FILE = RAW / "analysis_template.xlsx"

RANDOM_STATE = 42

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


def ensure_dirs():
    for p in (STAGING, PROCESSED, WAREHOUSE_DB.parent, CHARTS, TABLES, MODELS):
        p.mkdir(parents=True, exist_ok=True)
