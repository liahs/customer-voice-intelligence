"""Activity 11 - Business decision layer.

Builds the management KPI view, a prioritised action list (scored on evidence), a static HTML
dashboard and fills the supplied analysis template workbook.
"""
import base64
import html
import shutil

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from config import CHARTS, OUT, PROCESSED, TABLES, TEMPLATE_FILE, ensure_dirs
from config import read_table as T

KPI_COLUMNS = ["KPI", "Value", "Segment / Filter", "Interpretation", "Recommended Action"]
BLANK_TEMPLATE = {
    "Pipeline Design": ["Stage", "Input", "Transformation", "Output", "Validation / Evidence"],
    "Warehouse Design": ["Table", "Type", "Grain", "Key Fields", "Purpose"],
    "NLP Experiment": ["Step", "Method / Model", "Parameters", "Metric", "Result", "Interpretation"],
    "Mining Analysis": ["Technique", "Variables", "Result", "Business Meaning", "Evidence"],
    "Business KPI Dashboard": KPI_COLUMNS,
    "Test Cases": ["Test ID", "Component", "Input / Condition", "Expected Result", "Actual Result", "Pass / Fail"],
}
DASHBOARD_CHARTS = ["12_resolution_band_outcomes.png", "05_repeat_by_sentiment.png", "08_customer_segments_pca.png",
                    "10_topic_share_negativity.png", "06_channel_issue_heatmap.png",
                    "13_repeat_purchase_odds_ratios.png"]


def inr(v):
    """Indian rupees in lakh (1 lakh = 100,000)."""
    return f"₹{v / 1e5:,.1f} lakh"


def first_segment(seg, key):
    """The row of the first segment whose name contains `key`, or None if that segment did not emerge."""
    s = seg.filter(like=key, axis=0)
    return s.iloc[0] if len(s) else None


def seg_row(seg, key, label, interp, action):
    """KPI row for a named K-Means segment; empty if the segment did not emerge (e.g. on sample data)."""
    s = first_segment(seg, key)
    if s is None:
        return []
    interpretation = interp.format(n=s.negative_rate, r=s.repeat_rate)
    return [(label, f"{int(s.customers)}", "K-Means segment", interpretation, action)]


def kpis(df):
    """Headline KPIs with interpretation and the action each one supports."""
    band = T("outcomes_by_resolution_band.csv", index_col=0)
    seg = T("customer_segment_outcomes.csv", index_col=0)
    scen = T("scenario_resolution_cap_12h.csv").iloc[0]
    neg = df.Is_Negative == 1
    pos = df.Reference_Sentiment == "Positive"
    neg_revenue = df.loc[neg, "Customer_Revenue_INR"].sum()
    neg_rate = band.negative_rate
    rows = [
        ("Negative Sentiment Rate", f"{neg.mean():.1%}", "All feedback (n=2,400)",
         "1 in 4 records is negative; no region/channel/issue differs significantly", "Track monthly; target < 15%"),
        ("Revenue at Risk", inr(neg_revenue), "Revenue tied to negative feedback",
         f"{neg_revenue / df.Customer_Revenue_INR.sum():.1%} of revenue in scope",
         "Prioritise recovery of At-Risk Detractors"),
        ("Repeat Purchase Rate", f"{df.Repeat_Purchase_Flag.mean():.1%}", "All feedback",
         f"Positive {df[pos].Repeat_Purchase_Flag.mean():.0%} vs Negative {df[neg].Repeat_Purchase_Flag.mean():.0%}",
         "Use sentiment as early churn signal"),
        ("Average Resolution Time", f"{df.Resolution_Time_Hours.mean():.1f} h", "All feedback",
         f"Negative cases avg {df[neg].Resolution_Time_Hours.mean():.1f}h"
         f" vs positive {df[pos].Resolution_Time_Hours.mean():.1f}h",
         "Introduce 12h resolution SLA"),
        ("% resolved within 12h", f"{(df.Resolution_Time_Hours <= 12).mean():.1%}", "SLA compliance (proposed)",
         f"Negative rate {neg_rate['<=6h']:.0%}/{neg_rate['6-12h']:.0%} inside SLA"
         f" vs {neg_rate['12-24h']:.0%}/{neg_rate['>24h']:.0%} outside",
         "Target ≥ 85%"),
        ("Average CSAT", f"{df.CSAT_Score.mean():.2f} / 5", "All feedback",
         "CSAT tracks rating almost perfectly (rho 0.97)", "Report CSAT alongside sentiment"),
        ("Low-CSAT Rate (≤2.5)", f"{df.Low_CSAT_Flag.mean():.1%}", "All feedback",
         "Mirrors negative-sentiment rate", "Trigger callback workflow"),
        ("Top Topic by Revenue at Risk", "Customer Support", "Topic model (NMF)",
         "Highest negative rate (28.7%) but not statistically different from other topics",
         "Watchlist, not top priority"),
        *seg_row(seg, "At-Risk", "At-Risk Detractor customers", "{n:.0%} negative, {r:.0%} repeat",
                 "Service-recovery outreach"),
        *seg_row(seg, "Satisfied", "Satisfied Non-Returners", "Only {n:.0%} negative but {r:.0%} repeat",
                 "Re-engagement / loyalty offer"),
        ("Scenario: 12h SLA impact", f"{scen.negative_rate_now_model:.1%} → {scen.negative_rate_scenario:.1%}",
         "Model-based scenario",
         f"~{scen.expected_negatives_avoided:.0f} fewer negatives,"
         f" {inr(scen.revenue_at_risk_reduction_inr)} less revenue at risk",
         "Business case for SLA investment"),
    ]
    return pd.DataFrame(rows, columns=KPI_COLUMNS)


def recommendations(df):
    """Prioritised actions, scored as impact (1-5) x confidence (1-5) / effort (1-5)."""
    seg = T("customer_segment_outcomes.csv", index_col=0)
    scen = T("scenario_resolution_cap_12h.csv").iloc[0]
    band = T("outcomes_by_resolution_band.csv", index_col=0)
    hs = T("hotspots_segment_topic_fdr.csv").iloc[0]
    ar, sn = first_segment(seg, "At-Risk"), first_segment(seg, "Satisfied")
    over24 = df[df.Resolution_Time_Hours > 24]
    neg_rate = band.negative_rate

    recs = [
        ("Introduce a 12-hour resolution SLA with escalation at 8h",
         f"Negative rate {neg_rate['6-12h']:.0%} at 6-12h vs {neg_rate['12-24h']:.0%} at 12-24h;"
         f" resolution-time OR = 11.4 per SD; {scen.share_affected:.0%} of cases exceed 12h",
         f"Negative rate {scen.negative_rate_now_model:.0%} → ~{scen.negative_rate_scenario:.0%};"
         f" revenue at risk −{inr(scen.revenue_at_risk_reduction_inr)}",
         5, 4, 3),
        ("Zero-tolerance queue for cases open > 24h (auto-escalate to supervisor)",
         f"All {len(over24)} cases > 24h are negative (100%); repeat rate {band.loc['>24h', 'repeat_rate']:.0%}",
         f"Removes the worst-outcome tail; protects {inr(over24.Customer_Revenue_INR.sum())}",
         4, 5, 1),
    ]
    if ar is not None:
        recs.append(("Service-recovery outreach to At-Risk Detractors",
                     f"{int(ar.customers)} customers, {ar.negative_rate:.0%} negative, repeat {ar.repeat_rate:.0%},"
                     f" avg resolution {ar.avg_resolution_h:.1f}h",
                     f"Recover part of {inr(ar.revenue_at_risk_inr)} at risk; lift repeat rate in segment",
                     4, 4, 2))
    if sn is not None:
        recs.append(("Re-engagement campaign for Satisfied Non-Returners",
                     f"{int(sn.customers)} customers with {sn.negative_rate:.0%} negative but only"
                     f" {sn.repeat_rate:.0%} repeat - satisfaction is not converting",
                     f"Each +10pp repeat in segment ≈ {0.1 * sn.customers:.0f} more returning customers",
                     3, 4, 2))
    recs += [
        ("Deploy sentiment + resolution-time alerting in the CX dashboard (daily)",
         "Sentiment predicts repeat purchase (Positive OR 5.9 vs Negative); hold-out macro-F1 1.00 on in-domain text",
         "Earlier detection; enables SLA monitoring and weekly KPI review",
         3, 4, 2),
        ("Monitor (do not yet act on) Marketplace × Customer Support",
         f"Highest cell negative rate {hs.negative_rate:.0%} (n={int(hs.n)}),"
         f" but q={hs.q_value_fdr:.2f} after FDR correction - not significant",
         "Avoids spending on a possibly random pattern; revisit with more data",
         2, 2, 1),
        ("Upgrade text pipeline before using it on real, free-form feedback",
         "Challenge set accuracy: lexicon 45%, +negation 64%, TF-IDF LR 50% (vs 100% in-domain)",
         "Reliable sentiment on real comments (negation, sarcasm, Hinglish)",
         3, 5, 4),
    ]
    r = pd.DataFrame(recs, columns=["Action", "Evidence", "Expected KPI Impact", "Impact", "Confidence", "Effort"])
    r["Priority_Score"] = (r.Impact * r.Confidence / r.Effort).round(2)
    r = r.sort_values("Priority_Score", ascending=False).reset_index(drop=True)
    r.insert(0, "Priority", range(1, len(r) + 1))
    return r


def img64(name):
    """A chart as base64, so the dashboard is a single self-contained file."""
    return base64.b64encode((CHARTS / name).read_bytes()).decode()


def build_html(k, r):
    """Static HTML dashboard: KPI tiles, the action table and the evidence charts."""
    esc = html.escape
    tiles = "".join(f'<div class="tile"><div class="v">{esc(v)}</div><div class="l">{esc(n)}</div></div>'
                    for n, v in k[["KPI", "Value"]].head(7).values)
    actions = r[["Priority", "Action", "Evidence", "Expected KPI Impact", "Priority_Score"]].values
    rec_rows = "".join(f"<tr><td>{p}</td><td><b>{esc(a)}</b></td><td>{esc(e)}</td><td>{esc(i)}</td><td>{s}</td></tr>"
                       for p, a, e, i, s in actions)
    imgs = "".join(f'<figure><img src="data:image/png;base64,{img64(c)}"></figure>' for c in DASHBOARD_CHARTS)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>InsightRetail India - Customer Voice Intelligence Dashboard</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f5f6f8;color:#1d2330}}
header{{background:#1d2330;color:#fff;padding:20px 32px}} header h1{{margin:0;font-size:20px}} header p{{margin:4px 0 0;opacity:.75;font-size:13px}}
main{{padding:24px 32px;max-width:1300px;margin:auto}} h2{{font-size:15px;margin:28px 0 10px;text-transform:uppercase;letter-spacing:.04em;color:#4a5262}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}}
.tile{{background:#fff;border-radius:8px;padding:14px 16px;box-shadow:0 1px 2px #0001}} .v{{font-size:22px;font-weight:700}} .l{{font-size:12px;color:#5b6473;margin-top:4px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:14px}} figure{{margin:0;background:#fff;border-radius:8px;padding:8px}} img{{width:100%}}
table{{width:100%;border-collapse:collapse;background:#fff;border-radius:8px;overflow:hidden;font-size:13px}}
th,td{{padding:8px 10px;border-bottom:1px solid #e6e8ec;text-align:left;vertical-align:top}} th{{background:#eef0f3}}
.note{{font-size:12px;color:#5b6473}}
</style></head><body>
<header><h1>InsightRetail India · Customer Voice Intelligence</h1><p>Management KPI view · 2,400 feedback records · 1,114 customers · source: warehouse/cvi_warehouse.db</p></header>
<main>
<h2>Headline KPIs</h2><div class="tiles">{tiles}</div>
<h2>Prioritised actions (score = impact × confidence ÷ effort)</h2>
<table><tr><th>#</th><th>Action</th><th>Evidence</th><th>Expected KPI impact</th><th>Score</th></tr>{rec_rows}</table>
<h2>Evidence</h2><div class="grid">{imgs}</div>
<p class="note">Associational analysis on an anonymised, partly synthetic dataset; scenario impacts are model-based estimates, not causal guarantees.</p>
</main></body></html>"""


def open_template(out):
    """Copy the course template if present; otherwise build a blank one with the same sheets (public sample run)."""
    if TEMPLATE_FILE.exists():
        shutil.copy(TEMPLATE_FILE, out)
        return load_workbook(out)
    wb = Workbook()
    wb.remove(wb.active)
    for sheet, cols in BLANK_TEMPLATE.items():
        wb.create_sheet(sheet).append(cols)
    return wb


def pipeline_design_rows():
    val = T("ingestion_validation_log.csv")
    recon = T("warehouse_reconciliation.csv")
    pre = T("nlp_preprocessing_log.csv")
    return [
        ("1 Ingest", "client_customer_voice.xlsx (2,400 x 15)",
         "Read Excel sheet 'Customer Voice'; add _ingested_at, _source_file lineage cols",
         "data/staging/stg_customer_voice.csv",
         f"{(val.status == 'PASS').sum()}/{len(val)} checkpoints PASS (schema, PK, nulls, domains, ranges, formats)"
         " - ingestion_validation_log.csv"),
        ("2 Clean & standardise", "Staging CSV",
         "Trim/Title-case labels, whitespace normalisation, dedupe on Feedback_ID, null policy (median by issue),"
         " P99 winsorisation of resolution time",
         "data/processed/customer_voice_clean.csv",
         "transformation_rules.csv: 0 dups, 0 nulls, 24 rows capped at 26.4h; rating-label consistency 0 mismatches"),
        ("3 Feature engineering", "Clean table",
         "Is_Negative, Sentiment_Score, Low_CSAT_Flag, Revenue_Per_Order, revenue/resolution/order bands,"
         " text length, opinion word",
         "29-column analytical table", "Row count preserved 2,400 = 2,400"),
        ("4 Load warehouse", "Analytical table",
         "Star schema: fact_feedback + 6 dimensions, surrogate keys, reporting views", "warehouse/cvi_warehouse.db",
         f"Reconciliation {(recon.status == 'PASS').sum()}/{len(recon)} PASS (row count, revenue sum, negatives,"
         " orphans)"),
        ("5 NLP preprocess", "Feedback_Text",
         "Lower-case, strip punct, phrase-join, tokenise, stop words, domain stop words, lemmatise, entity removal",
         "tokens column",
         f"Vocabulary {pre.vocab_size.iloc[0]} → {pre.vocab_size.iloc[-1]};"
         f" avg tokens {pre.avg_tokens_per_doc.iloc[0]} → {pre.avg_tokens_per_doc.iloc[-1]}"),
        ("6 Models", "Tokens + structured KPIs",
         "Sentiment classifiers, NMF/LDA topics, K-Means, Apriori, logistic driver models",
         "customer_voice_integrated.csv + outputs/tables",
         "Hold-out metrics, CV, silhouette, NMI/ARI, bootstrap CIs, FDR"),
        ("7 Publish", "Tables + charts", "KPI view, prioritised actions, HTML dashboard, this workbook",
         "outputs/dashboard.html", "Automated tests - test_results.csv"),
    ]


WAREHOUSE_DESIGN_ROWS = [
    ("fact_feedback", "Fact", "1 row per feedback record (Feedback_ID)",
     "feedback_id (PK); customer/region/channel/product/issue/source keys (FK)",
     "Measures: rating, sentiment, revenue snapshot, orders, repeat flag, resolution h, CSAT"),
    ("dim_customer", "Dimension", "1 row per Customer_ID (1,114)", "customer_key (SK), customer_id (NK)",
     "Customer roll-ups; feedback_count. Revenue/region kept on fact - vary per record in source"),
    ("dim_region", "Dimension", "1 row per region (5)", "region_key, region_name", "Geographic slicing"),
    ("dim_channel", "Dimension", "1 row per channel (4)", "channel_key, channel_name, channel_type",
     "Digital / Third-party / Physical grouping"),
    ("dim_product", "Dimension", "1 row per product category (5)", "product_key, product_category",
     "Category slicing"),
    ("dim_issue", "Dimension", "1 row per issue category (8)", "issue_key, issue_category, issue_domain",
     "Fulfilment / Service / Digital / Commercial / Product grouping"),
    ("dim_source", "Dimension", "1 row per feedback source (5)", "source_key, feedback_source, solicited",
     "Solicited vs unsolicited bias checks"),
    ("v_kpi_by_issue", "Reporting view", "1 row per issue", "issue_category",
     "Negative rate, CSAT, resolution, repeat, revenue at risk"),
    ("v_kpi_by_channel_region", "Reporting view", "1 row per channel x region", "channel_name, region_name",
     "Channel/region KPI matrix"),
]


def nlp_experiment_rows():
    pre = T("nlp_preprocessing_log.csv")
    sent = T("sentiment_model_comparison.csv")
    chal = T("sentiment_challenge_summary.csv")
    topics = T("topic_model_comparison.csv")
    rows = [(f"Preprocess {s}", "Rule-based", "-", "Vocabulary size", v, ex[:90])
            for s, v, ex in pre[["step", "vocab_size", "example"]].values]
    rows += [(f"Sentiment: {m}", m.split(". ")[-1], "80/20 stratified split, seed 42; 5-fold CV",
              "Accuracy / macro-F1 / kappa", f"acc {a:.3f}, F1 {f:.3f}, kappa {kp:.3f}",
              "In-domain text is templated: one opinion word decides the label")
             for m, a, f, kp in sent[["model", "accuracy", "macro_f1", "cohen_kappa"]].values]
    rows += [(f"Sentiment OOD: {m}", m.split(": ")[-1], "22 realistic hand-written sentences", "Accuracy / macro-F1",
              f"acc {a:.3f}, F1 {f:.3f}", "Fails on negation, sarcasm, implicit complaints - real-world limitation")
             for m, a, f in chal[["model", "accuracy", "macro_f1"]].values]
    rows += [(f"Topics {e}: {m}", m, "k=8, seed 42", "NMI / ARI / purity vs Issue_Category",
              f"NMI {n:.3f}, ARI {a:.3f}, purity {p:.3f}",
              "With channel/category words topics follow channel, not theme" if "exp1" in e
              else "Theme-only corpus recovers issue categories")
             for e, m, n, a, p in topics[["experiment", "model", "NMI_vs_issue", "ARI_vs_issue",
                                          "purity_vs_issue"]].values]
    return rows


def mining_analysis_rows():
    km = T("kmeans_model_selection.csv")
    segp = T("customer_segments_profile.csv")
    rules = T("association_rules.csv")
    rows = [("K-Means (k selection)", "8 standardised customer features",
             "; ".join(f"k={a}: sil {b:.3f}" for a, b in km[["k", "silhouette"]].values[:5]),
             "k=2 best silhouette but too coarse; k=4 chosen for actionable segments",
             "kmeans_model_selection.csv, 07_kmeans_selection.png")]
    seg_cols = ["segment_name", "customers", "share_of_customers", "negative_share", "repeat_rate", "avg_resolution_h"]
    rows += [("K-Means segment", "avg rating/CSAT/resolution, neg share, repeat, revenue, orders, feedback count",
              f"{int(c)} customers ({s:.0%}); neg {n:.0%}; repeat {rp:.0%}; res {rh:.1f}h", nm,
              "customer_segments_profile.csv, 08_customer_segments_pca.png")
             for nm, c, s, n, rp, rh in segp[seg_cols].values]
    top_rules = rules.groupby("consequents").head(4)[["antecedents", "consequents", "support", "confidence", "lift"]]
    rule_items = "Issue, Channel, Region, Category, Source, Resolution band -> Sentiment / Repeat"
    rows += [("Apriori association rule", rule_items, f"{a} => {c}  (support {s:.3f}, conf {cf:.2f}, lift {lift:.2f})",
              "Slow resolution (12-24h, >24h) appears in nearly every strong rule", "association_rules.csv")
             for a, c, s, cf, lift in top_rules.values]
    return rows


def dashboard_rows(k, r):
    action_cols = ["Priority", "Action", "Evidence", "Expected KPI Impact", "Impact", "Confidence", "Effort",
                   "Priority_Score"]
    return ([tuple(x) for x in k.values] + [("", "", "", "", "")] +
            [(f"ACTION #{p}: {a}", f"score {s}", e, i, f"Impact {im} / Conf {cf} / Effort {ef}")
             for p, a, e, i, im, cf, ef, s in r[action_cols].values])


def test_case_rows():
    path = TABLES / "test_results.csv"
    return [tuple(x) for x in pd.read_csv(path).values] if path.exists() else []


def write_sheet(ws, rows):
    """Append rows under the template header, style the header, wrap text and size the columns."""
    hdr_fill = PatternFill("solid", fgColor="1D2330")
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = hdr_fill
    for row in rows:
        ws.append(list(row))
    for col in ws.columns:
        longest = max(len(str(c.value or "")) for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(60, max(14, longest * 0.9))
        for c in col[1:]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"


def fill_template(k, r):
    """Fill the course's analysis template workbook with this project's evidence."""
    out = OUT / "Completed_Analysis_Template.xlsx"
    wb = open_template(out)
    sheets = {
        "Pipeline Design": pipeline_design_rows(),
        "Warehouse Design": WAREHOUSE_DESIGN_ROWS,
        "NLP Experiment": nlp_experiment_rows(),
        "Mining Analysis": mining_analysis_rows(),
        "Business KPI Dashboard": dashboard_rows(k, r),
        "Test Cases": test_case_rows(),
    }
    for name, rows in sheets.items():
        write_sheet(wb[name], rows)
    wb.save(out)
    return out


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_integrated.csv")
    k = kpis(df)
    k.to_csv(TABLES / "management_kpi_view.csv", index=False)
    r = recommendations(df)
    r.to_csv(TABLES / "prioritised_recommendations.csv", index=False)
    (OUT / "dashboard.html").write_text(build_html(k, r), encoding="utf-8")
    out = fill_template(k, r)
    pd.set_option("display.max_colwidth", 70)
    print(k[["KPI", "Value", "Interpretation"]].to_string(index=False))
    print("\n", r[["Priority", "Action", "Priority_Score"]].to_string(index=False))
    print("\nWrote", OUT / "dashboard.html", "and", out)


if __name__ == "__main__":
    main()
