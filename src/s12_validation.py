"""Activity 12 - Validation: automated test cases across the whole workflow.

Each test records: id, component, condition, expected, actual, pass/fail -> test_results.csv
(also written into the 'Test Cases' sheet of the analysis template by s11).
"""
import sqlite3

import pandas as pd

from config import PROCESSED, RAW_FILE, RAW_SHEET, TABLES, WAREHOUSE_DB, ensure_dirs, read_table
from s03_clean_features import P99
from s06_mining import MIN_RULE_RECORDS
from s07_nlp_preprocess import preprocess
from s08_sentiment import BEST_MODEL, lexicon_predict, lexicon_predict_negation
from s09_topics import FINAL_CORPUS

CRITICAL_FIELDS = ["Rating", "CSAT_Score", "Feedback_Text", "Customer_Revenue_INR"]


class TestLog:
    """Collects test results in the layout of the template's 'Test Cases' sheet."""

    def __init__(self):
        self.rows = []

    def check(self, tid, comp, cond, expected, actual, ok):
        self.rows.append({"Test ID": tid, "Component": comp, "Input / Condition": cond,
                          "Expected Result": str(expected), "Actual Result": str(actual),
                          "Pass / Fail": "PASS" if ok else "FAIL"})


def ingestion_and_cleaning_tests(t, raw, clean):
    """TC01-TC06."""
    v = read_table("ingestion_validation_log.csv")
    fails = (v.status == "FAIL").sum()
    t.check("TC01", "Ingestion", "All validation checkpoints on raw file", "0 FAIL", f"{fails} FAIL", fails == 0)
    t.check("TC02", "Ingestion", "Row count raw vs clean", "2400 = 2400", f"{len(raw)} = {len(clean)}",
            len(raw) == len(clean))
    dups = clean.Feedback_ID.duplicated()
    t.check("TC03", "Cleaning", "Feedback_ID unique after cleaning", "0 duplicates", dups.sum(), not dups.any())
    nulls = clean[CRITICAL_FIELDS].isna().sum().sum()
    t.check("TC04", "Cleaning", "No nulls in critical fields", "0 nulls", int(nulls), nulls == 0)
    capped_ok = clean.Resolution_Time_Capped.max() <= clean.Resolution_Time_Hours.quantile(P99) + 1e-9
    raw_kept = clean.Resolution_Time_Hours.max() == raw.Resolution_Time_Hours.max()
    t.check("TC05", "Features", "Resolution_Time_Capped <= P99 and raw column preserved",
            "max capped <= P99; raw max unchanged",
            f"{clean.Resolution_Time_Capped.max():.1f} / raw {clean.Resolution_Time_Hours.max():.1f}",
            capped_ok and raw_kept)
    agree = clean.Is_Negative == (clean.Reference_Sentiment == "Negative")
    t.check("TC06", "Features", "Is_Negative equals Reference_Sentiment=='Negative'", "100% agreement",
            f"{agree.mean():.0%}", agree.all())


def warehouse_tests(t, clean):
    """TC07-TC10: the warehouse matches the processed source."""
    con = sqlite3.connect(WAREHOUSE_DB)

    def q(sql):
        return con.execute(sql).fetchone()[0]

    fact_rows = q("SELECT COUNT(*) FROM fact_feedback")
    t.check("TC07", "Warehouse", "Fact rows = source rows", len(clean), fact_rows, fact_rows == len(clean))
    revenue = q("SELECT SUM(customer_revenue_inr) FROM fact_feedback")
    t.check("TC08", "Warehouse", "Sum of revenue reconciles to source", round(clean.Customer_Revenue_INR.sum(), 2),
            round(revenue, 2), abs(revenue - clean.Customer_Revenue_INR.sum()) < 0.01)
    orphans = q("""SELECT COUNT(*) FROM fact_feedback f LEFT JOIN dim_customer c USING(customer_key)
                   LEFT JOIN dim_channel ch USING(channel_key)
                   WHERE c.customer_key IS NULL OR ch.channel_key IS NULL""")
    t.check("TC09", "Warehouse", "Referential integrity fact -> dimensions", "0 orphan rows", orphans, orphans == 0)
    view_neg = q("SELECT SUM(negative_rate*feedback_count) FROM v_kpi_by_issue")
    t.check("TC10", "Warehouse", "Reporting view v_kpi_by_issue reproduces negative count",
            int(clean.Is_Negative.sum()), round(view_neg), round(view_neg) == clean.Is_Negative.sum())
    con.close()


def nlp_and_sentiment_tests(t, nlp):
    """TC11-TC16: pre-processing behaviour, lexicon rules, model quality and no train/test leakage."""
    tokens = preprocess("The App Experience experience was NOT good!!")
    t.check("TC11", "NLP preprocessing", "'The App Experience experience was NOT good!!'",
            "['app_experience', 'not', 'good']", tokens, tokens == ["app_experience", "not", "good"])
    same = preprocess("Delivery delay was slow") == preprocess("Delivery delay was slow")
    t.check("TC12", "NLP preprocessing", "Deterministic: same input twice", "identical output",
            "identical" if same else "different", same)
    t.check("TC13", "Sentiment", "lexicon('price poor')", "Negative", lexicon_predict("price poor"),
            lexicon_predict("price poor") == "Negative")
    t.check("TC14", "Sentiment", "negation lexicon('not good')", "Negative", lexicon_predict_negation("not good"),
            lexicon_predict_negation("not good") == "Negative")
    sm = read_table("sentiment_model_comparison.csv").set_index("model")
    lr, maj = sm.loc[BEST_MODEL, "macro_f1"], sm.loc["Majority-class reference", "macro_f1"]
    t.check("TC15", "Sentiment", "LR hold-out macro-F1 beats majority baseline", f"> {maj}", lr, lr > maj)
    test_rows = nlp[nlp.in_test_split]
    leak = test_rows.Feedback_ID.isin(nlp[~nlp.in_test_split].Feedback_ID).sum()
    t.check("TC16", "Sentiment", "No train/test overlap of Feedback_ID", "0 overlap", leak, leak == 0)


def topic_and_mining_tests(t, nlp):
    """TC17-TC21."""
    tc = read_table("topic_model_comparison.csv")
    nmi = tc[(tc.experiment == FINAL_CORPUS) & (tc.model == "NMF (TF-IDF)")].NMI_vs_issue.iloc[0]
    t.check("TC17", "Topics", "NMF theme topics align with Issue_Category", "NMI >= 0.9", nmi, nmi >= 0.9)
    share_total = nlp.Topic.value_counts(normalize=True).sum()
    t.check("TC18", "Topics", "Topic shares sum to 100%", "1.0", round(share_total, 6), abs(share_total - 1) < 1e-9)
    seg = read_table("customer_segment_assignments.csv")
    t.check("TC19", "Mining", "Every customer assigned to exactly one segment", nlp.Customer_ID.nunique(),
            seg.Customer_ID.nunique(),
            seg.Customer_ID.nunique() == nlp.Customer_ID.nunique() and not seg.Customer_ID.duplicated().any())
    km = read_table("kmeans_model_selection.csv").set_index("k")
    t.check("TC20", "Mining", "Chosen k=4 silhouette > 0 (non-random structure)", "> 0", km.loc[4, "silhouette"],
            km.loc[4, "silhouette"] > 0)
    ar = read_table("association_rules.csv")
    t.check("TC21", "Mining", "All reported rules have lift > 1 and support >= 50 records", "true",
            f"min lift {ar.lift.min()}, min support n {round(ar.support.min() * len(nlp))}",
            (ar.lift > 1).all() and (ar.support * len(nlp) >= MIN_RULE_RECORDS - 0.5).all())


def integrated_and_decision_tests(t, nlp):
    """TC22-TC24."""
    rar = nlp.loc[nlp.Is_Negative == 1, "Customer_Revenue_INR"].sum()
    by_topic = read_table("topic_business_relevance.csv").revenue_at_risk_inr.sum()
    t.check("TC22", "Integrated KPIs", "Revenue at risk by topic sums to total", round(rar, 2), round(by_topic, 2),
            abs(rar - by_topic) < 1)
    hs = read_table("hotspots_segment_topic_fdr.csv")
    q_ge_p = hs.q_value_fdr >= hs.p_value - 1e-9
    t.check("TC23", "Integrated KPIs", "FDR q-values >= raw p-values", "true", f"{q_ge_p.mean():.0%}", q_ge_p.all())
    sc = read_table("scenario_resolution_cap_12h.csv").iloc[0]
    t.check("TC24", "Decision layer", "Scenario reduces negative rate (sanity: direction)", "scenario < now",
            f"{sc.negative_rate_scenario:.3f} < {sc.negative_rate_now_model:.3f}",
            sc.negative_rate_scenario < sc.negative_rate_now_model)


def main():
    ensure_dirs()
    raw = pd.read_excel(RAW_FILE, sheet_name=RAW_SHEET)
    clean = pd.read_csv(PROCESSED / "customer_voice_clean.csv")
    nlp = pd.read_csv(PROCESSED / "customer_voice_integrated.csv")

    t = TestLog()
    ingestion_and_cleaning_tests(t, raw, clean)
    warehouse_tests(t, clean)
    nlp_and_sentiment_tests(t, nlp)
    topic_and_mining_tests(t, nlp)
    integrated_and_decision_tests(t, nlp)

    r = pd.DataFrame(t.rows)
    r.to_csv(TABLES / "test_results.csv", index=False)
    pd.set_option("display.max_colwidth", 55)
    print(r.to_string(index=False))
    print(f"\n{(r['Pass / Fail'] == 'PASS').sum()}/{len(r)} tests passed")
    if (r["Pass / Fail"] == "FAIL").any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
