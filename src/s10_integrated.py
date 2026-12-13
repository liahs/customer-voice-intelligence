"""Activity 10 - Integrated customer intelligence.

Links text intelligence (predicted sentiment, topic) and mining output (customer segment) with
structured outcomes (revenue, repeat purchase, CSAT, resolution time).
  1. Drivers of repeat purchase: logistic regression -> odds ratios with 95% CI
  2. Drivers of negative sentiment: logistic regression on operational features
  3. Hotspot detection: segment x topic cells tested vs baseline (binomial, Benjamini-Hochberg FDR)
  4. Segment x topic risk matrix: revenue at risk by customer segment and topic
  5. Scenario: effect of capping resolution time at 12h (model-based, associational)
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from config import CV_FOLDS, PROCESSED, RANDOM_STATE, RESOLUTION_BANDS, TABLES, ensure_dirs, read_table
from plotting import BLUE, RED, REF_GREY, plt, save_chart

N_BOOTSTRAP = 300          # bootstrap resamples (of customers) for the odds-ratio CIs
FDR_LEVEL = 0.10           # BH false discovery rate for hotspots (output column: "significant_fdr_10pct")
RESOLUTION_CAP_H = 12      # scenario cap in hours (also in the file name and the s11 texts: change together)

NUMERIC = ["Resolution_Time_Hours", "Customer_Revenue_INR", "Order_Count"]
REPEAT_CATS = ["predicted_sentiment", "Topic", "Channel", "Region", "Product_Category"]
NEGATIVE_CATS = ["Topic", "Channel", "Region", "Product_Category", "Feedback_Source"]
HOTSPOT_DIMS = ["Channel", "Region", "Product_Category", "Feedback_Source"]


def logit():
    """Near-unpenalised logistic regression, so coefficients read as plain odds ratios."""
    return LogisticRegression(C=1e4, max_iter=5000)


def bh_fdr(p):
    """Benjamini-Hochberg q-values for an array of p-values."""
    p = np.asarray(p)
    n = len(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(np.argsort(p)[::-1]):
        prev = min(prev, p[i] * n / (n - rank))
        q[i] = prev
    return q


def odds_ratio_table(X, y, names, groups, n_boot=N_BOOTSTRAP):
    """Fit a logistic regression and return odds ratios with 95% cluster-bootstrap CIs.

    Records are nested in customers (2,400 records, 1,114 customers), so each resample draws
    customers with replacement and keeps all of their records together.
    """
    model = logit().fit(X, y)
    rng = np.random.default_rng(RANDOM_STATE)
    codes, uniq = pd.factorize(groups)
    rows_of = [np.flatnonzero(codes == g) for g in range(len(uniq))]
    boots = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_of[g] for g in picked])
        boots.append(logit().fit(X[idx], y[idx]).coef_[0])
    boots = np.array(boots)
    t = pd.DataFrame({"feature": names,
                      "coef": model.coef_[0],
                      "odds_ratio": np.exp(model.coef_[0]),
                      "or_ci_low": np.exp(np.percentile(boots, 2.5, axis=0)),
                      "or_ci_high": np.exp(np.percentile(boots, 97.5, axis=0))})
    t["ci_excludes_1"] = (t.or_ci_low > 1) | (t.or_ci_high < 1)
    return model, t.round(4).sort_values("coef", key=abs, ascending=False)


def design(df, numeric, cats):
    """Design matrix: standardised numeric columns + one-hot categoricals (first level dropped)."""
    Xn = StandardScaler().fit_transform(df[numeric])
    D = pd.get_dummies(df[cats], drop_first=True).astype(float)
    return np.hstack([Xn, D.values]), numeric + list(D.columns)


def load_data():
    """Records with predicted sentiment and topic, plus each customer's K-Means segment name."""
    df = pd.read_csv(PROCESSED / "customer_voice_nlp.csv")
    seg = read_table("customer_segment_assignments.csv", index_col=0)
    prof = read_table("customer_segments_profile.csv", index_col=0)
    df["Customer_Segment"] = df.Customer_ID.map(seg.cluster).map(prof.segment_name)
    df["Pred_Negative"] = (df.predicted_sentiment == "Negative").astype(int)
    df["Pred_Positive"] = (df.predicted_sentiment == "Positive").astype(int)
    return df


def driver_model(df, cats, target, cv):
    """Odds-ratio table and cross-validated ROC-AUC for one outcome."""
    X, names = design(df, NUMERIC, cats)
    y = df[target].values
    _, table = odds_ratio_table(X, y, names, df.Customer_ID.values)
    proba = cross_val_predict(logit(), X, y, cv=cv, method="predict_proba")[:, 1]
    return table, roc_auc_score(y, proba)


def driver_models(df):
    """Sections 1-2: drivers of repeat purchase and of negative sentiment."""
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    orr, auc = driver_model(df, REPEAT_CATS, "Repeat_Purchase_Flag", cv)
    orr.to_csv(TABLES / "repeat_purchase_drivers_odds_ratios.csv", index=False)
    print(f"REPEAT PURCHASE model: 5-fold CV ROC-AUC = {auc:.3f}\n", orr.head(12).to_string(index=False))

    orn, auc2 = driver_model(df, NEGATIVE_CATS, "Is_Negative", cv)
    orn.to_csv(TABLES / "negative_sentiment_drivers_odds_ratios.csv", index=False)
    print(f"\nNEGATIVE SENTIMENT model: 5-fold CV ROC-AUC = {auc2:.3f}\n", orn.head(10).to_string(index=False))

    summary = pd.DataFrame([
        {"model": "Repeat purchase ~ predicted sentiment + topic + resolution + revenue + orders"
                  " + channel/region/category", "cv_roc_auc": auc},
        {"model": "Negative sentiment ~ resolution + revenue + orders + topic + channel/region/category/source",
         "cv_roc_auc": auc2},
    ]).round(4)
    summary.to_csv(TABLES / "integrated_models_summary.csv", index=False)
    return orr


def resolution_bands(df):
    """Negative rate, repeat rate and CSAT per resolution-time band (the effect in plain numbers)."""
    band = df.groupby("Resolution_Band", observed=True).agg(
        n=("Feedback_ID", "count"),
        negative_rate=("Is_Negative", "mean"),
        repeat_rate=("Repeat_Purchase_Flag", "mean"),
        avg_csat=("CSAT_Score", "mean"))
    band = band.reindex(RESOLUTION_BANDS).round(4)
    band.to_csv(TABLES / "outcomes_by_resolution_band.csv")
    print("\nOutcomes by resolution band\n", band.to_string())
    return band


def hotspots(df):
    """Section 3: test every segment x topic cell against the overall negative rate, with FDR control."""
    base = df.Is_Negative.mean()
    rows = []
    for dim in HOTSPOT_DIMS:
        for (level, topic), g in df.groupby([dim, "Topic"]):
            k, n = g.Is_Negative.sum(), len(g)
            rows.append({"dimension": dim, "segment": level, "topic": topic, "n": n, "negatives": k,
                         "negative_rate": k / n,
                         "lift_vs_base": (k / n) / base,
                         "p_value": stats.binomtest(k, n, base, alternative="greater").pvalue,
                         "revenue_at_risk_inr": g.loc[g.Is_Negative == 1, "Customer_Revenue_INR"].sum()})
    hs = pd.DataFrame(rows)
    hs["q_value_fdr"] = bh_fdr(hs.p_value)
    hs["significant_fdr_10pct"] = hs.q_value_fdr < FDR_LEVEL
    hs = hs.round(4).sort_values("p_value")
    hs.to_csv(TABLES / "hotspots_segment_topic_fdr.csv", index=False)
    print(f"\nHOTSPOTS: {len(hs)} cells tested; significant at FDR 10%: {hs.significant_fdr_10pct.sum()}")
    print(hs.head(10).to_string(index=False))


def segment_risk(df):
    """Section 4: revenue at risk by customer segment x topic, and outcomes per segment."""
    negative = df[df.Is_Negative == 1]
    rm = negative.pivot_table(index="Customer_Segment", columns="Topic", values="Customer_Revenue_INR",
                              aggfunc="sum", fill_value=0).round(0)
    rm.to_csv(TABLES / "revenue_at_risk_segment_x_topic.csv")

    segk = df.groupby("Customer_Segment").agg(
        feedback=("Feedback_ID", "count"),
        customers=("Customer_ID", "nunique"),
        negative_rate=("Is_Negative", "mean"),
        repeat_rate=("Repeat_Purchase_Flag", "mean"),
        avg_csat=("CSAT_Score", "mean"),
        avg_resolution_h=("Resolution_Time_Hours", "mean"),
        total_revenue=("Customer_Revenue_INR", "sum"))
    segk["revenue_at_risk_inr"] = negative.groupby("Customer_Segment").Customer_Revenue_INR.sum()
    segk["share_of_revenue_at_risk"] = segk.revenue_at_risk_inr / segk.revenue_at_risk_inr.sum()
    segk = segk.round(4).sort_values("revenue_at_risk_inr", ascending=False)
    segk.to_csv(TABLES / "customer_segment_outcomes.csv")
    print("\nCustomer segment outcomes\n", segk.to_string())


def resolution_cap_scenario(df):
    """Section 5: modelled effect of capping resolution time (associational, not a forecast)."""
    Xs = df[["Resolution_Time_Hours"]].values
    neg_model = LogisticRegression(max_iter=1000).fit(Xs, df.Is_Negative)
    rep_model = LogisticRegression(max_iter=1000).fit(Xs, df.Repeat_Purchase_Flag)
    capped = np.minimum(Xs, RESOLUTION_CAP_H)
    p0, p1 = neg_model.predict_proba(Xs)[:, 1], neg_model.predict_proba(capped)[:, 1]
    r0, r1 = rep_model.predict_proba(Xs)[:, 1], rep_model.predict_proba(capped)[:, 1]
    affected = (Xs[:, 0] > RESOLUTION_CAP_H).sum()
    scen = pd.DataFrame([{
        "scenario": f"Cap resolution time at {RESOLUTION_CAP_H}h",
        "records_affected": int(affected),
        "share_affected": affected / len(df),
        "negative_rate_now_model": p0.mean(),
        "negative_rate_scenario": p1.mean(),
        "expected_negatives_avoided": (p0 - p1).sum(),
        "repeat_rate_now_model": r0.mean(),
        "repeat_rate_scenario": r1.mean(),
        "expected_additional_repeat_customers_records": (r1 - r0).sum(),
        "revenue_at_risk_reduction_inr": ((p0 - p1) * df.Customer_Revenue_INR).sum(),
    }]).round(4)
    scen.to_csv(TABLES / "scenario_resolution_cap_12h.csv", index=False)
    print("\nSCENARIO\n", scen.T.to_string())


def plot_resolution_bands(band):
    """Chart 12: negative rate (bars) and repeat rate (line) by resolution band."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(band.index, band.negative_rate * 100, color=RED, label="Negative rate")
    ax.plot(band.index, band.repeat_rate * 100, color=BLUE, marker="o", label="Repeat rate")
    for i, (neg, rep) in enumerate(zip(band.negative_rate, band.repeat_rate)):
        ax.text(i, neg * 100 + 2, f"{neg:.0%}", ha="center", color=RED)
        ax.text(i + 0.12, rep * 100 - 7, f"{rep:.0%}", ha="left", color=BLUE,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set(ylabel="%", xlabel="Resolution time band", title="Slow resolution -> more negatives, fewer repeat buyers",
           ylim=(0, 110))
    ax.legend(frameon=False)
    save_chart(fig, "12_resolution_band_outcomes.png")


def plot_repeat_odds_ratios(orr):
    """Chart 13: top repeat-purchase odds ratios with bootstrap CIs (region/category omitted)."""
    o = orr[~orr.feature.str.startswith(("Region", "Product_Category"))].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(o.odds_ratio, o.feature, xerr=[o.odds_ratio - o.or_ci_low, o.or_ci_high - o.odds_ratio],
                fmt="o", color=BLUE)
    ax.axvline(1, color=REF_GREY, ls="--")
    ax.set_xscale("log")
    ax.set(xlabel="Odds ratio for repeat purchase (log scale, 95% bootstrap CI)", title="Drivers of repeat purchase")
    save_chart(fig, "13_repeat_purchase_odds_ratios.png")


def main():
    ensure_dirs()
    df = load_data()
    orr = driver_models(df)
    band = resolution_bands(df)
    hotspots(df)
    segment_risk(df)
    resolution_cap_scenario(df)
    df.to_csv(PROCESSED / "customer_voice_integrated.csv", index=False)
    plot_resolution_bands(band)
    plot_repeat_odds_ratios(orr)


if __name__ == "__main__":
    main()
