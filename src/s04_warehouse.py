"""Activity 4 - Analytical warehouse (star schema) in SQLite.

Grain of the fact table: ONE ROW PER FEEDBACK RECORD (Feedback_ID).
Customer revenue / order count vary between a customer's records in the source, so they are
stored on the fact as feedback-time snapshot measures rather than as fixed customer attributes.
"""
import sqlite3

import pandas as pd

from config import PROCESSED, TABLES, WAREHOUSE_DB, ensure_dirs

DDL = """
DROP TABLE IF EXISTS fact_feedback;
DROP TABLE IF EXISTS dim_customer;
DROP TABLE IF EXISTS dim_region;
DROP TABLE IF EXISTS dim_channel;
DROP TABLE IF EXISTS dim_product;
DROP TABLE IF EXISTS dim_issue;
DROP TABLE IF EXISTS dim_source;

CREATE TABLE dim_customer (customer_key INTEGER PRIMARY KEY, customer_id TEXT UNIQUE NOT NULL,
                           feedback_count INTEGER, first_feedback_id TEXT);
CREATE TABLE dim_region  (region_key INTEGER PRIMARY KEY, region_name TEXT UNIQUE NOT NULL);
CREATE TABLE dim_channel (channel_key INTEGER PRIMARY KEY, channel_name TEXT UNIQUE NOT NULL,
                          channel_type TEXT);
CREATE TABLE dim_product (product_key INTEGER PRIMARY KEY, product_category TEXT UNIQUE NOT NULL);
CREATE TABLE dim_issue   (issue_key INTEGER PRIMARY KEY, issue_category TEXT UNIQUE NOT NULL,
                          issue_domain TEXT);
CREATE TABLE dim_source  (source_key INTEGER PRIMARY KEY, feedback_source TEXT UNIQUE NOT NULL,
                          solicited TEXT);

CREATE TABLE fact_feedback (
    feedback_id TEXT PRIMARY KEY,
    customer_key INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    region_key   INTEGER NOT NULL REFERENCES dim_region(region_key),
    channel_key  INTEGER NOT NULL REFERENCES dim_channel(channel_key),
    product_key  INTEGER NOT NULL REFERENCES dim_product(product_key),
    issue_key    INTEGER NOT NULL REFERENCES dim_issue(issue_key),
    source_key   INTEGER NOT NULL REFERENCES dim_source(source_key),
    feedback_text TEXT,
    rating INTEGER, reference_sentiment TEXT, is_negative INTEGER, sentiment_score INTEGER,
    customer_revenue_inr REAL, order_count INTEGER, repeat_purchase_flag INTEGER,
    resolution_time_hours REAL, csat_score REAL, low_csat_flag INTEGER
);
CREATE INDEX ix_fact_issue ON fact_feedback(issue_key);
CREATE INDEX ix_fact_channel ON fact_feedback(channel_key);
CREATE INDEX ix_fact_region ON fact_feedback(region_key);
"""

CHANNEL_TYPE = {"App": "Digital", "Web": "Digital", "Marketplace": "Third-party", "Store": "Physical"}
ISSUE_DOMAIN = {"Delivery Delay": "Fulfilment", "Packaging": "Fulfilment", "Product Availability": "Fulfilment",
                "Refund Delay": "Service", "Customer Support": "Service", "App Experience": "Digital",
                "Pricing": "Commercial", "Product Quality": "Product"}
SOLICITED = {"Survey": "Solicited", "Email": "Solicited", "Chat": "Service contact",
             "Review": "Unsolicited", "Social": "Unsolicited"}

# Reporting views = the 'semantic layer' used by the dashboard
VIEWS = """
DROP VIEW IF EXISTS v_kpi_by_issue;
CREATE VIEW v_kpi_by_issue AS
SELECT i.issue_category, i.issue_domain, COUNT(*) AS feedback_count,
       ROUND(AVG(f.is_negative), 4) AS negative_rate,
       ROUND(AVG(f.csat_score), 3) AS avg_csat,
       ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_h,
       ROUND(AVG(f.repeat_purchase_flag), 4) AS repeat_rate,
       ROUND(SUM(CASE WHEN f.is_negative = 1 THEN f.customer_revenue_inr ELSE 0 END), 2) AS revenue_at_risk_inr
FROM fact_feedback f JOIN dim_issue i USING (issue_key)
GROUP BY i.issue_category, i.issue_domain;

DROP VIEW IF EXISTS v_kpi_by_channel_region;
CREATE VIEW v_kpi_by_channel_region AS
SELECT c.channel_name, r.region_name, COUNT(*) AS feedback_count,
       ROUND(AVG(f.is_negative), 4) AS negative_rate,
       ROUND(AVG(f.csat_score), 3) AS avg_csat,
       ROUND(AVG(f.repeat_purchase_flag), 4) AS repeat_rate
FROM fact_feedback f JOIN dim_channel c USING (channel_key) JOIN dim_region r USING (region_key)
GROUP BY c.channel_name, r.region_name;
"""


# dimension table -> (source column, surrogate key, natural-key column, optional derived (column, mapping))
DIMENSIONS = {
    "dim_region": ("Region", "region_key", "region_name", None),
    "dim_channel": ("Channel", "channel_key", "channel_name", ("channel_type", CHANNEL_TYPE)),
    "dim_product": ("Product_Category", "product_key", "product_category", None),
    "dim_issue": ("Issue_Category", "issue_key", "issue_category", ("issue_domain", ISSUE_DOMAIN)),
    "dim_source": ("Feedback_Source", "source_key", "feedback_source", ("solicited", SOLICITED)),
}

# fact column -> processed-data column
FACT_COLUMNS = {
    "feedback_id": "Feedback_ID", "customer_key": "customer_key", "region_key": "region_key",
    "channel_key": "channel_key", "product_key": "product_key", "issue_key": "issue_key",
    "source_key": "source_key", "feedback_text": "Feedback_Text", "rating": "Rating",
    "reference_sentiment": "Reference_Sentiment", "is_negative": "Is_Negative",
    "sentiment_score": "Sentiment_Score", "customer_revenue_inr": "Customer_Revenue_INR",
    "order_count": "Order_Count", "repeat_purchase_flag": "Repeat_Purchase_Flag",
    "resolution_time_hours": "Resolution_Time_Hours", "csat_score": "CSAT_Score",
    "low_csat_flag": "Low_CSAT_Flag",
}


def build_dim(values, key, name, extra=None):
    """A dimension table: sorted natural values with surrogate keys 1..n, plus an optional derived column."""
    d = pd.DataFrame({name: sorted(values)})
    d.insert(0, key, range(1, len(d) + 1))
    if extra:
        col, mapping = extra
        d[col] = d[name].map(mapping)
    return d


def build_dimensions(df):
    """The six dimension tables, keyed by table name (customer first, then DIMENSIONS)."""
    cust = (df.groupby("Customer_ID")
              .agg(feedback_count=("Feedback_ID", "count"), first_feedback_id=("Feedback_ID", "min"))
              .reset_index().rename(columns={"Customer_ID": "customer_id"}))
    cust.insert(0, "customer_key", range(1, len(cust) + 1))
    dims = {"dim_customer": cust}
    for table, (src, key, natural, extra) in DIMENSIONS.items():
        dims[table] = build_dim(df[src].unique(), key, natural, extra)
    return dims


def build_fact(df, dims):
    """One row per feedback record, with surrogate keys looked up from the dimensions."""
    cust = dims["dim_customer"]
    f = df.merge(cust[["customer_key", "customer_id"]], left_on="Customer_ID", right_on="customer_id")
    for table, (src, key, natural, _) in DIMENSIONS.items():
        f = f.merge(dims[table][[key, natural]], left_on=src, right_on=natural)
    return pd.DataFrame({fact_col: f[src_col] for fact_col, src_col in FACT_COLUMNS.items()})


def reconcile(df, con):
    """Five checks that the warehouse holds exactly what the processed source holds."""
    def q(sql):
        return con.execute(sql).fetchone()[0]

    recon = pd.DataFrame([
        ("Fact row count = source rows", len(df), q("SELECT COUNT(*) FROM fact_feedback")),
        ("Distinct customers", df.Customer_ID.nunique(), q("SELECT COUNT(*) FROM dim_customer")),
        ("Sum revenue (INR)", round(df.Customer_Revenue_INR.sum(), 2),
         round(q("SELECT SUM(customer_revenue_inr) FROM fact_feedback"), 2)),
        ("Negative count", int(df.Is_Negative.sum()), q("SELECT SUM(is_negative) FROM fact_feedback")),
        ("Orphan fact rows (no issue dim)", 0,
         q("SELECT COUNT(*) FROM fact_feedback f LEFT JOIN dim_issue i USING(issue_key) WHERE i.issue_key IS NULL")),
    ], columns=["check", "source", "warehouse"])
    recon["status"] = (recon.source == recon.warehouse).map({True: "PASS", False: "FAIL"})
    recon.to_csv(TABLES / "warehouse_reconciliation.csv", index=False)
    print(recon.to_string(index=False))


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_clean.csv")
    con = sqlite3.connect(WAREHOUSE_DB)
    con.executescript(DDL)

    dims = build_dimensions(df)
    for table, d in dims.items():
        d.to_sql(table, con, if_exists="append", index=False)
    build_fact(df, dims).to_sql("fact_feedback", con, if_exists="append", index=False)
    con.executescript(VIEWS)
    con.commit()

    reconcile(df, con)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') "
                                        "ORDER BY type, name")]
    print("\nTables:", tables)
    kpi = pd.read_sql("SELECT * FROM v_kpi_by_issue ORDER BY negative_rate DESC", con)
    print("\nv_kpi_by_issue:\n", kpi.to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
