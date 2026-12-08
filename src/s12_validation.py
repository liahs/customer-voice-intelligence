"""Activity 12 - Validation: automated test cases across the whole workflow.

Each test records: id, component, condition, expected, actual, pass/fail -> test_results.csv
(also written into the 'Test Cases' sheet of the analysis template by s11).
"""
import sqlite3

import pandas as pd

from config import PROCESSED, RAW_FILE, RAW_SHEET, TABLES, WAREHOUSE_DB, ensure_dirs
from s07_nlp_preprocess import preprocess
from s08_sentiment import lexicon_predict, lexicon_predict_negation

RESULTS = []


def check(tid, comp, cond, expected, actual, ok):
    RESULTS.append({"Test ID": tid, "Component": comp, "Input / Condition": cond, "Expected Result": str(expected),
                    "Actual Result": str(actual), "Pass / Fail": "PASS" if ok else "FAIL"})


def main():
    ensure_dirs()
    raw = pd.read_excel(RAW_FILE, sheet_name=RAW_SHEET)
    clean = pd.read_csv(PROCESSED / "customer_voice_clean.csv")
    nlp = pd.read_csv(PROCESSED / "customer_voice_integrated.csv")
    con = sqlite3.connect(WAREHOUSE_DB)
    q = lambda s: con.execute(s).fetchone()[0]

    v = pd.read_csv(TABLES / "ingestion_validation_log.csv")
    check("TC01", "Ingestion", "All validation checkpoints on raw file", "0 FAIL", f"{(v.status == 'FAIL').sum()} FAIL", (v.status == "FAIL").sum() == 0)
    check("TC02", "Ingestion", "Row count raw vs clean", "2400 = 2400", f"{len(raw)} = {len(clean)}", len(raw) == len(clean))
    check("TC03", "Cleaning", "Feedback_ID unique after cleaning", "0 duplicates", clean.Feedback_ID.duplicated().sum(), not clean.Feedback_ID.duplicated().any())
    check("TC04", "Cleaning", "No nulls in critical fields", "0 nulls", int(clean[["Rating", "CSAT_Score", "Feedback_Text", "Customer_Revenue_INR"]].isna().sum().sum()),
          clean[["Rating", "CSAT_Score", "Feedback_Text", "Customer_Revenue_INR"]].isna().sum().sum() == 0)
    check("TC05", "Features", "Resolution_Time_Capped <= P99 and raw column preserved", "max capped <= P99; raw max unchanged",
          f"{clean.Resolution_Time_Capped.max():.1f} / raw {clean.Resolution_Time_Hours.max():.1f}",
          clean.Resolution_Time_Capped.max() <= clean.Resolution_Time_Hours.quantile(0.99) + 1e-9 and clean.Resolution_Time_Hours.max() == raw.Resolution_Time_Hours.max())
    check("TC06", "Features", "Is_Negative equals Reference_Sentiment=='Negative'", "100% agreement",
          f"{(clean.Is_Negative == (clean.Reference_Sentiment == 'Negative')).mean():.0%}", (clean.Is_Negative == (clean.Reference_Sentiment == "Negative")).all())
    check("TC07", "Warehouse", "Fact rows = source rows", len(clean), q("SELECT COUNT(*) FROM fact_feedback"), q("SELECT COUNT(*) FROM fact_feedback") == len(clean))
    check("TC08", "Warehouse", "Sum of revenue reconciles to source", round(clean.Customer_Revenue_INR.sum(), 2),
          round(q("SELECT SUM(customer_revenue_inr) FROM fact_feedback"), 2), abs(q("SELECT SUM(customer_revenue_inr) FROM fact_feedback") - clean.Customer_Revenue_INR.sum()) < 0.01)
    orphans = q("""SELECT COUNT(*) FROM fact_feedback f LEFT JOIN dim_customer c USING(customer_key) LEFT JOIN dim_channel ch USING(channel_key)
                   WHERE c.customer_key IS NULL OR ch.channel_key IS NULL""")
    check("TC09", "Warehouse", "Referential integrity fact -> dimensions", "0 orphan rows", orphans, orphans == 0)
    view_neg = q("SELECT SUM(negative_rate*feedback_count) FROM v_kpi_by_issue")
    check("TC10", "Warehouse", "Reporting view v_kpi_by_issue reproduces negative count", int(clean.Is_Negative.sum()), round(view_neg), round(view_neg) == clean.Is_Negative.sum())
    t = preprocess("The App Experience experience was NOT good!!")
    check("TC11", "NLP preprocessing", "'The App Experience experience was NOT good!!'", "['app_experience', 'not', 'good']", t, t == ["app_experience", "not", "good"])
    check("TC12", "NLP preprocessing", "Deterministic: same input twice", "identical output", "identical" if preprocess("Delivery delay was slow") == preprocess("Delivery delay was slow") else "different",
          preprocess("Delivery delay was slow") == preprocess("Delivery delay was slow"))
    check("TC13", "Sentiment", "lexicon('price poor')", "Negative", lexicon_predict("price poor"), lexicon_predict("price poor") == "Negative")
    check("TC14", "Sentiment", "negation lexicon('not good')", "Negative", lexicon_predict_negation("not good"), lexicon_predict_negation("not good") == "Negative")
    sm = pd.read_csv(TABLES / "sentiment_model_comparison.csv").set_index("model")
    lr, maj = sm.loc["C. TF-IDF + Logistic Regression", "macro_f1"], sm.loc["Majority-class reference", "macro_f1"]
    check("TC15", "Sentiment", "LR hold-out macro-F1 beats majority baseline", f"> {maj}", lr, lr > maj)
    test_rows = nlp[nlp.in_test_split]
    leak = test_rows.Feedback_ID.isin(nlp[~nlp.in_test_split].Feedback_ID).sum()
    check("TC16", "Sentiment", "No train/test overlap of Feedback_ID", "0 overlap", leak, leak == 0)
    tc = pd.read_csv(TABLES / "topic_model_comparison.csv")
    nmi = tc.query("experiment == 'exp2_theme_only' and model == 'NMF (TF-IDF)'").NMI_vs_issue.iloc[0]
    check("TC17", "Topics", "NMF theme topics align with Issue_Category", "NMI >= 0.9", nmi, nmi >= 0.9)
    check("TC18", "Topics", "Topic shares sum to 100%", "1.0", round(nlp.Topic.value_counts(normalize=True).sum(), 6), abs(nlp.Topic.value_counts(normalize=True).sum() - 1) < 1e-9)
    seg = pd.read_csv(TABLES / "customer_segment_assignments.csv")
    check("TC19", "Mining", "Every customer assigned to exactly one segment", nlp.Customer_ID.nunique(), seg.Customer_ID.nunique(),
          seg.Customer_ID.nunique() == nlp.Customer_ID.nunique() and not seg.Customer_ID.duplicated().any())
    km = pd.read_csv(TABLES / "kmeans_model_selection.csv").set_index("k")
    check("TC20", "Mining", "Chosen k=4 silhouette > 0 (non-random structure)", "> 0", km.loc[4, "silhouette"], km.loc[4, "silhouette"] > 0)
    ar = pd.read_csv(TABLES / "association_rules.csv")
    check("TC21", "Mining", "All reported rules have lift > 1 and support >= 50 records", "true", f"min lift {ar.lift.min()}, min support n {round(ar.support.min() * len(nlp))}",
          (ar.lift > 1).all() and (ar.support * len(nlp) >= 49.5).all())
    rar = nlp.loc[nlp.Is_Negative == 1, "Customer_Revenue_INR"].sum()
    k_by_topic = pd.read_csv(TABLES / "topic_business_relevance.csv").revenue_at_risk_inr.sum()
    check("TC22", "Integrated KPIs", "Revenue at risk by topic sums to total", round(rar, 2), round(k_by_topic, 2), abs(rar - k_by_topic) < 1)
    hs = pd.read_csv(TABLES / "hotspots_segment_topic_fdr.csv")
    check("TC23", "Integrated KPIs", "FDR q-values >= raw p-values", "true", f"{(hs.q_value_fdr >= hs.p_value - 1e-9).mean():.0%}", (hs.q_value_fdr >= hs.p_value - 1e-9).all())
    sc = pd.read_csv(TABLES / "scenario_resolution_cap_12h.csv").iloc[0]
    check("TC24", "Decision layer", "Scenario reduces negative rate (sanity: direction)", "scenario < now",
          f"{sc.negative_rate_scenario:.3f} < {sc.negative_rate_now_model:.3f}", sc.negative_rate_scenario < sc.negative_rate_now_model)

    r = pd.DataFrame(RESULTS)
    r.to_csv(TABLES / "test_results.csv", index=False)
    pd.set_option("display.max_colwidth", 55)
    print(r.to_string(index=False))
    print(f"\n{(r['Pass / Fail'] == 'PASS').sum()}/{len(r)} tests passed")
    con.close()
    if (r["Pass / Fail"] == "FAIL").any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
