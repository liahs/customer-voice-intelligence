"""Activity 10 - Integrated customer intelligence.

Links text intelligence (predicted sentiment, topic) and mining output (customer segment) with
structured outcomes (revenue, repeat purchase, CSAT, resolution time).
  1. Drivers of repeat purchase: logistic regression -> odds ratios with 95% CI
  2. Drivers of negative sentiment: logistic regression on operational features
  3. Hotspot detection: segment x topic cells tested vs baseline (binomial, Benjamini-Hochberg FDR)
  4. Segment x topic risk matrix: revenue at risk by customer segment and topic
  5. Scenario: effect of capping resolution time at 12h (model-based, associational)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from config import CHARTS, PROCESSED, RANDOM_STATE, TABLES, ensure_dirs


def bh_fdr(p):
    p = np.asarray(p); n = len(p); order = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k); q[i] = prev
    return q


def odds_ratio_table(X, y, names, groups, n_boot=300):
    """Logistic regression (near-unpenalised) on standardised numeric + dummy features, bootstrap CIs.

    Cluster bootstrap: records are nested in customers (2,400 records, 1,114 customers), so each
    resample draws customers with replacement and keeps all of their records together.
    """
    model = LogisticRegression(C=1e4, max_iter=5000).fit(X, y)
    rng = np.random.default_rng(RANDOM_STATE)
    codes, uniq = pd.factorize(groups)
    rows_of = [np.flatnonzero(codes == g) for g in range(len(uniq))]
    boots = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_of[g] for g in picked])
        boots.append(LogisticRegression(C=1e4, max_iter=5000).fit(X[idx], y[idx]).coef_[0])
    boots = np.array(boots)
    t = pd.DataFrame({"feature": names, "coef": model.coef_[0], "odds_ratio": np.exp(model.coef_[0]),
                      "or_ci_low": np.exp(np.percentile(boots, 2.5, axis=0)),
                      "or_ci_high": np.exp(np.percentile(boots, 97.5, axis=0))})
    t["ci_excludes_1"] = (t.or_ci_low > 1) | (t.or_ci_high < 1)
    return model, t.round(4).sort_values("coef", key=abs, ascending=False)


def design(df, numeric, cats):
    Xn = StandardScaler().fit_transform(df[numeric])
    D = pd.get_dummies(df[cats], drop_first=True).astype(float)
    return np.hstack([Xn, D.values]), numeric + list(D.columns)


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_nlp.csv")
    seg = pd.read_csv(TABLES / "customer_segment_assignments.csv", index_col=0)
    prof = pd.read_csv(TABLES / "customer_segments_profile.csv", index_col=0)
    df["Customer_Segment"] = df.Customer_ID.map(seg.cluster).map(prof.segment_name)
    df["Pred_Negative"] = (df.predicted_sentiment == "Negative").astype(int)
    df["Pred_Positive"] = (df.predicted_sentiment == "Positive").astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Repeat purchase drivers -----------------------------------------------------------
    num = ["Resolution_Time_Hours", "Customer_Revenue_INR", "Order_Count"]
    cats = ["predicted_sentiment", "Topic", "Channel", "Region", "Product_Category"]
    X, names = design(df, num, cats)
    y = df.Repeat_Purchase_Flag.values
    _, orr = odds_ratio_table(X, y, names, df.Customer_ID.values)
    auc = roc_auc_score(y, cross_val_predict(LogisticRegression(C=1e4, max_iter=5000), X, y, cv=cv, method="predict_proba")[:, 1])
    orr.to_csv(TABLES / "repeat_purchase_drivers_odds_ratios.csv", index=False)
    print(f"REPEAT PURCHASE model: 5-fold CV ROC-AUC = {auc:.3f}\n", orr.head(12).to_string(index=False))

    # 2. Negative sentiment drivers (operational) -------------------------------------------
    num2 = ["Resolution_Time_Hours", "Customer_Revenue_INR", "Order_Count"]
    cats2 = ["Topic", "Channel", "Region", "Product_Category", "Feedback_Source"]
    X2, names2 = design(df, num2, cats2)
    y2 = df.Is_Negative.values
    _, orn = odds_ratio_table(X2, y2, names2, df.Customer_ID.values)
    auc2 = roc_auc_score(y2, cross_val_predict(LogisticRegression(C=1e4, max_iter=5000), X2, y2, cv=cv, method="predict_proba")[:, 1])
    orn.to_csv(TABLES / "negative_sentiment_drivers_odds_ratios.csv", index=False)
    print(f"\nNEGATIVE SENTIMENT model: 5-fold CV ROC-AUC = {auc2:.3f}\n", orn.head(10).to_string(index=False))
    models_summary = pd.DataFrame([{"model": "Repeat purchase ~ predicted sentiment + topic + resolution + revenue + orders + channel/region/category", "cv_roc_auc": auc},
                                   {"model": "Negative sentiment ~ resolution + revenue + orders + topic + channel/region/category/source", "cv_roc_auc": auc2}]).round(4)
    models_summary.to_csv(TABLES / "integrated_models_summary.csv", index=False)

    # Resolution-time effect in plain numbers
    band = df.groupby("Resolution_Band", observed=True).agg(n=("Feedback_ID", "count"), negative_rate=("Is_Negative", "mean"),
                                                            repeat_rate=("Repeat_Purchase_Flag", "mean"), avg_csat=("CSAT_Score", "mean"))
    band = band.reindex(["<=6h", "6-12h", "12-24h", ">24h"]).round(4)
    band.to_csv(TABLES / "outcomes_by_resolution_band.csv")
    print("\nOutcomes by resolution band\n", band.to_string())

    # 3. Hotspot detection with FDR ----------------------------------------------------------
    base = df.Is_Negative.mean()
    rows = []
    for dim in ["Channel", "Region", "Product_Category", "Feedback_Source", "Customer_Segment"]:
        for (a, t), g in df.groupby([dim, "Topic"]):
            if dim == "Customer_Segment":
                continue
            k, n = g.Is_Negative.sum(), len(g)
            rows.append({"dimension": dim, "segment": a, "topic": t, "n": n, "negatives": k, "negative_rate": k / n,
                         "lift_vs_base": (k / n) / base,
                         "p_value": stats.binomtest(k, n, base, alternative="greater").pvalue,
                         "revenue_at_risk_inr": g.loc[g.Is_Negative == 1, "Customer_Revenue_INR"].sum()})
    hs = pd.DataFrame(rows)
    hs["q_value_fdr"] = bh_fdr(hs.p_value)
    hs["significant_fdr_10pct"] = hs.q_value_fdr < 0.10
    hs = hs.round(4).sort_values("p_value")
    hs.to_csv(TABLES / "hotspots_segment_topic_fdr.csv", index=False)
    print(f"\nHOTSPOTS: {len(hs)} cells tested; significant at FDR 10%: {hs.significant_fdr_10pct.sum()}")
    print(hs.head(10).to_string(index=False))

    # 4. Customer segment x topic risk matrix --------------------------------------------------
    rm = df[df.Is_Negative == 1].pivot_table(index="Customer_Segment", columns="Topic", values="Customer_Revenue_INR",
                                             aggfunc="sum", fill_value=0).round(0)
    rm.to_csv(TABLES / "revenue_at_risk_segment_x_topic.csv")
    segk = df.groupby("Customer_Segment").agg(feedback=("Feedback_ID", "count"), customers=("Customer_ID", "nunique"),
                                             negative_rate=("Is_Negative", "mean"), repeat_rate=("Repeat_Purchase_Flag", "mean"),
                                             avg_csat=("CSAT_Score", "mean"), avg_resolution_h=("Resolution_Time_Hours", "mean"),
                                             total_revenue=("Customer_Revenue_INR", "sum"))
    segk["revenue_at_risk_inr"] = df[df.Is_Negative == 1].groupby("Customer_Segment").Customer_Revenue_INR.sum()
    segk["share_of_revenue_at_risk"] = segk.revenue_at_risk_inr / segk.revenue_at_risk_inr.sum()
    segk = segk.round(4).sort_values("revenue_at_risk_inr", ascending=False)
    segk.to_csv(TABLES / "customer_segment_outcomes.csv")
    print("\nCustomer segment outcomes\n", segk.to_string())

    # 5. Scenario: cap resolution time at 12h -------------------------------------------------
    Xs = df[["Resolution_Time_Hours"]].values
    m = LogisticRegression(max_iter=1000).fit(Xs, df.Is_Negative)
    mr = LogisticRegression(max_iter=1000).fit(Xs, df.Repeat_Purchase_Flag)
    capped = np.minimum(Xs, 12)
    p0, p1 = m.predict_proba(Xs)[:, 1], m.predict_proba(capped)[:, 1]
    r0, r1 = mr.predict_proba(Xs)[:, 1], mr.predict_proba(capped)[:, 1]
    affected = (Xs[:, 0] > 12).sum()
    scen = pd.DataFrame([{
        "scenario": "Cap resolution time at 12h", "records_affected": int(affected), "share_affected": affected / len(df),
        "negative_rate_now_model": p0.mean(), "negative_rate_scenario": p1.mean(),
        "expected_negatives_avoided": (p0 - p1).sum(),
        "repeat_rate_now_model": r0.mean(), "repeat_rate_scenario": r1.mean(),
        "expected_additional_repeat_customers_records": (r1 - r0).sum(),
        "revenue_at_risk_reduction_inr": ((p0 - p1) * df.Customer_Revenue_INR).sum(),
    }]).round(4)
    scen.to_csv(TABLES / "scenario_resolution_cap_12h.csv", index=False)
    print("\nSCENARIO\n", scen.T.to_string())

    df.to_csv(PROCESSED / "customer_voice_integrated.csv", index=False)

    # charts
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(band.index, band.negative_rate * 100, color="#c4453a", label="Negative rate")
    ax.plot(band.index, band.repeat_rate * 100, color="#2f6db5", marker="o", label="Repeat rate")
    for i, (a, b_) in enumerate(zip(band.negative_rate, band.repeat_rate)):
        ax.text(i, a * 100 + 2, f"{a:.0%}", ha="center", color="#c4453a"); ax.text(i + 0.12, b_ * 100 - 7, f"{b_:.0%}", ha="left", color="#2f6db5", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set(ylabel="%", xlabel="Resolution time band", title="Slow resolution -> more negatives, fewer repeat buyers", ylim=(0, 110))
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(CHARTS / "12_resolution_band_outcomes.png"); plt.close(fig)

    o = orr[~orr.feature.str.startswith(("Region", "Product_Category"))].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(o.odds_ratio, o.feature, xerr=[o.odds_ratio - o.or_ci_low, o.or_ci_high - o.odds_ratio], fmt="o", color="#2f6db5")
    ax.axvline(1, color="grey", ls="--"); ax.set_xscale("log")
    ax.set(xlabel="Odds ratio for repeat purchase (log scale, 95% bootstrap CI)", title="Drivers of repeat purchase")
    fig.tight_layout(); fig.savefig(CHARTS / "13_repeat_purchase_odds_ratios.png"); plt.close(fig)


if __name__ == "__main__":
    main()
