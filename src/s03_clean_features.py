"""Activity 3 - Data quality rules & feature preparation.

Staging CSV -> cleaned, standardised, feature-enriched analytical table (processed CSV).
Every transformation rule is logged to outputs/tables/transformation_rules.csv.
"""
import pandas as pd

from config import PROCESSED, STAGING, TABLES, ensure_dirs

RULES = []


def rule(rid, column, description, affected):
    RULES.append({"rule_id": rid, "column": column, "rule": description, "rows_affected": int(affected)})


def main():
    ensure_dirs()
    df = pd.read_csv(STAGING / "stg_customer_voice.csv")
    n0 = len(df)

    # --- Standardisation rules -------------------------------------------------
    cat_cols = ["Region", "Channel", "Product_Category", "Issue_Category", "Reference_Sentiment", "Feedback_Source"]
    for c in cat_cols:
        before = df[c].copy()
        df[c] = df[c].astype(str).str.strip().str.title().replace({"Csat": "CSAT"})
        # keep multi-word categories in canonical form
        rule("T1", c, "Trim whitespace and Title-Case categorical labels", (before != df[c]).sum())

    before = df["Feedback_Text"].copy()
    df["Feedback_Text"] = df["Feedback_Text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    rule("T2", "Feedback_Text", "Collapse repeated whitespace, trim", (before != df["Feedback_Text"]).sum())

    # --- De-duplication ------------------------------------------------------------
    dup = df.duplicated(subset=["Feedback_ID"], keep="first")
    df = df[~dup]
    rule("T3", "Feedback_ID", "Drop duplicate Feedback_ID (keep first)", dup.sum())

    # --- Missing values (policy defined even though none present) -------------------
    for c, policy in [("CSAT_Score", "median by Issue_Category"), ("Resolution_Time_Hours", "median by Issue_Category")]:
        na = df[c].isna()
        df.loc[na, c] = df.groupby("Issue_Category")[c].transform("median")[na]
        rule("T4", c, f"Impute nulls with {policy}", na.sum())
    na_text = df["Feedback_Text"].isin(["", "nan"])
    df = df[~na_text]
    rule("T5", "Feedback_Text", "Drop rows with empty text (cannot be used for NLP)", na_text.sum())

    # --- Outliers: cap resolution time at P99 (winsorise) ---------------------------
    p99 = df["Resolution_Time_Hours"].quantile(0.99)
    out = df["Resolution_Time_Hours"] > p99
    df["Resolution_Time_Capped"] = df["Resolution_Time_Hours"].clip(upper=p99)
    rule("T6", "Resolution_Time_Hours", f"Winsorise at P99 = {p99:.1f}h into Resolution_Time_Capped (raw kept)", out.sum())

    # --- Consistency check: rating vs reference sentiment ---------------------------
    expected = df["Rating"].map({1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"})
    mismatch = expected != df["Reference_Sentiment"]
    rule("Q1", "Rating/Reference_Sentiment", "Check rating band agrees with label (1-2 Neg, 3 Neu, 4-5 Pos)", mismatch.sum())

    # --- Customer-level inconsistency (documented, not 'fixed') ---------------------
    g = df.groupby("Customer_ID")
    for c in ["Region", "Customer_Revenue_INR", "Order_Count"]:
        varies = (g[c].transform("nunique") > 1)
        rule("Q2", c, "Value differs across rows of same Customer_ID -> treated as feedback-level snapshot", varies.sum())

    # --- Derived structured features ------------------------------------------------
    df["Is_Negative"] = (df["Reference_Sentiment"] == "Negative").astype(int)
    df["Sentiment_Score"] = df["Reference_Sentiment"].map({"Negative": -1, "Neutral": 0, "Positive": 1})
    df["Low_CSAT_Flag"] = (df["CSAT_Score"] <= 2.5).astype(int)
    df["Revenue_Per_Order"] = (df["Customer_Revenue_INR"] / df["Order_Count"]).round(2)
    df["Revenue_Band"] = pd.qcut(df["Customer_Revenue_INR"], 4, labels=["Q1-Low", "Q2", "Q3", "Q4-High"])
    df["Resolution_Band"] = pd.cut(df["Resolution_Time_Hours"], [0, 6, 12, 24, float("inf")],
                                   labels=["<=6h", "6-12h", "12-24h", ">24h"])
    df["Order_Frequency_Band"] = pd.cut(df["Order_Count"], [0, 3, 8, 100], labels=["Low (1-3)", "Mid (4-8)", "High (9+)"])
    rule("F1", "derived", "Is_Negative, Sentiment_Score, Low_CSAT_Flag(<=2.5), Revenue_Per_Order, bands", len(df))

    # --- Derived text features ------------------------------------------------------
    df["Text_Char_Len"] = df["Feedback_Text"].str.len()
    df["Text_Word_Count"] = df["Feedback_Text"].str.split().str.len()
    df["Opinion_Word"] = df["Feedback_Text"].str.extract(r"experience was (\w+)", expand=False).str.lower()
    rule("F2", "derived", "Text length, word count, extracted opinion word (template slot)", len(df))

    # --- Customer-level aggregates (for segmentation) --------------------------------
    df["Customer_Feedback_Count"] = g["Feedback_ID"].transform("count")

    df.to_csv(PROCESSED / "customer_voice_clean.csv", index=False)
    rules = pd.DataFrame(RULES)
    rules.to_csv(TABLES / "transformation_rules.csv", index=False)
    print(f"Rows in: {n0}  rows out: {len(df)}  columns: {df.shape[1]}")
    print(rules.to_string(index=False))


if __name__ == "__main__":
    main()
