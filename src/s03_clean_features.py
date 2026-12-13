"""Activity 3 - Data quality rules & feature preparation.

Staging CSV -> cleaned, standardised, feature-enriched analytical table (processed CSV).
Every transformation rule is logged to outputs/tables/transformation_rules.csv.
"""
import pandas as pd

from config import PROCESSED, RESOLUTION_BANDS, RESOLUTION_EDGES, STAGING, TABLES, ensure_dirs

P99 = 0.99                   # winsorisation quantile for resolution time
LOW_CSAT = 2.5               # CSAT at or below this counts as low (rule text F1 says "<=2.5")
CATEGORICAL = ["Region", "Channel", "Product_Category", "Issue_Category", "Reference_Sentiment", "Feedback_Source"]
RATING_TO_LABEL = {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}


class RuleLog:
    """Collects every transformation rule with the number of rows it affected."""

    def __init__(self):
        self.rows = []

    def add(self, rid, column, description, affected):
        self.rows.append({"rule_id": rid, "column": column, "rule": description, "rows_affected": int(affected)})


def standardise(df, log):
    """T1-T2: trim and Title-Case categorical labels; collapse whitespace in the text."""
    for c in CATEGORICAL:
        before = df[c].copy()
        df[c] = df[c].astype(str).str.strip().str.title().replace({"Csat": "CSAT"})
        log.add("T1", c, "Trim whitespace and Title-Case categorical labels", (before != df[c]).sum())
    before = df["Feedback_Text"].copy()
    df["Feedback_Text"] = df["Feedback_Text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    log.add("T2", "Feedback_Text", "Collapse repeated whitespace, trim", (before != df["Feedback_Text"]).sum())
    return df


def deduplicate(df, log):
    """T3: one row per Feedback_ID."""
    dup = df.duplicated(subset=["Feedback_ID"], keep="first")
    log.add("T3", "Feedback_ID", "Drop duplicate Feedback_ID (keep first)", dup.sum())
    return df[~dup]


def handle_missing(df, log):
    """T4-T5: impute numeric nulls by issue median; drop rows with no text (policy defined even if none present)."""
    for c in ["CSAT_Score", "Resolution_Time_Hours"]:
        na = df[c].isna()
        df.loc[na, c] = df.groupby("Issue_Category")[c].transform("median")[na]
        log.add("T4", c, "Impute nulls with median by Issue_Category", na.sum())
    no_text = df["Feedback_Text"].isin(["", "nan"])
    log.add("T5", "Feedback_Text", "Drop rows with empty text (cannot be used for NLP)", no_text.sum())
    return df[~no_text]


def cap_outliers(df, log):
    """T6: winsorise resolution time at P99 into a separate column (raw value kept)."""
    p99 = df["Resolution_Time_Hours"].quantile(P99)
    above = df["Resolution_Time_Hours"] > p99
    df["Resolution_Time_Capped"] = df["Resolution_Time_Hours"].clip(upper=p99)
    log.add("T6", "Resolution_Time_Hours", f"Winsorise at P99 = {p99:.1f}h into Resolution_Time_Capped (raw kept)",
            above.sum())
    return df


def consistency_checks(df, log):
    """Q1-Q2: documented, not fixed. Does the label follow the rating? Do customer attributes vary?"""
    mismatch = df["Rating"].map(RATING_TO_LABEL) != df["Reference_Sentiment"]
    log.add("Q1", "Rating/Reference_Sentiment", "Check rating band agrees with label (1-2 Neg, 3 Neu, 4-5 Pos)",
            mismatch.sum())
    g = df.groupby("Customer_ID")
    for c in ["Region", "Customer_Revenue_INR", "Order_Count"]:
        varies = g[c].transform("nunique") > 1
        log.add("Q2", c, "Value differs across rows of same Customer_ID -> treated as feedback-level snapshot",
                varies.sum())


def add_features(df, log):
    """F1-F2: structured flags and bands, text length and the template's opinion word."""
    df["Is_Negative"] = (df["Reference_Sentiment"] == "Negative").astype(int)
    df["Sentiment_Score"] = df["Reference_Sentiment"].map({"Negative": -1, "Neutral": 0, "Positive": 1})
    df["Low_CSAT_Flag"] = (df["CSAT_Score"] <= LOW_CSAT).astype(int)
    df["Revenue_Per_Order"] = (df["Customer_Revenue_INR"] / df["Order_Count"]).round(2)
    df["Revenue_Band"] = pd.qcut(df["Customer_Revenue_INR"], 4, labels=["Q1-Low", "Q2", "Q3", "Q4-High"])
    df["Resolution_Band"] = pd.cut(df["Resolution_Time_Hours"], RESOLUTION_EDGES, labels=RESOLUTION_BANDS)
    df["Order_Frequency_Band"] = pd.cut(df["Order_Count"], [0, 3, 8, 100],
                                        labels=["Low (1-3)", "Mid (4-8)", "High (9+)"])
    log.add("F1", "derived", "Is_Negative, Sentiment_Score, Low_CSAT_Flag(<=2.5), Revenue_Per_Order, bands", len(df))

    df["Text_Char_Len"] = df["Feedback_Text"].str.len()
    df["Text_Word_Count"] = df["Feedback_Text"].str.split().str.len()
    df["Opinion_Word"] = df["Feedback_Text"].str.extract(r"experience was (\w+)", expand=False).str.lower()
    log.add("F2", "derived", "Text length, word count, extracted opinion word (template slot)", len(df))

    # customer-level aggregate (for segmentation)
    df["Customer_Feedback_Count"] = df.groupby("Customer_ID")["Feedback_ID"].transform("count")
    return df


def main():
    ensure_dirs()
    df = pd.read_csv(STAGING / "stg_customer_voice.csv")
    n0 = len(df)
    log = RuleLog()

    df = standardise(df, log)
    df = deduplicate(df, log)
    df = handle_missing(df, log)
    df = cap_outliers(df, log)
    consistency_checks(df, log)
    df = add_features(df, log)

    df.to_csv(PROCESSED / "customer_voice_clean.csv", index=False)
    rules = pd.DataFrame(log.rows)
    rules.to_csv(TABLES / "transformation_rules.csv", index=False)
    print(f"Rows in: {n0}  rows out: {len(df)}  columns: {df.shape[1]}")
    print(rules.to_string(index=False))


if __name__ == "__main__":
    main()
