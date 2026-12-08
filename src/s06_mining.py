"""Activity 6 - Data mining.

(a) K-Means customer segmentation on customer-level behaviour + experience features,
    k chosen by silhouette score.
(b) Association rule mining (Apriori) over feedback 'baskets' of attributes, targeting
    rules whose consequent is Negative sentiment or No repeat purchase.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from config import CHARTS, PROCESSED, RANDOM_STATE, TABLES, ensure_dirs

FEATURES = ["avg_rating", "avg_csat", "avg_resolution_h", "negative_share", "repeat_rate",
            "avg_revenue", "avg_orders", "feedback_count"]


def customer_table(df):
    return df.groupby("Customer_ID").agg(
        avg_rating=("Rating", "mean"), avg_csat=("CSAT_Score", "mean"),
        avg_resolution_h=("Resolution_Time_Hours", "mean"), negative_share=("Is_Negative", "mean"),
        repeat_rate=("Repeat_Purchase_Flag", "mean"), avg_revenue=("Customer_Revenue_INR", "mean"),
        avg_orders=("Order_Count", "mean"), feedback_count=("Feedback_ID", "count"),
    )


def name_segment(row, overall):
    if row.negative_share >= 0.5 and row.repeat_rate < overall.repeat_rate:
        base = "At-Risk Detractors"
    elif row.negative_share < 0.1 and row.repeat_rate < overall.repeat_rate - 0.2:
        base = "Satisfied Non-Returners"
    elif row.avg_csat >= overall.avg_csat + 0.5 and row.repeat_rate >= overall.repeat_rate:
        base = "Loyal Promoters"
    else:
        base = "Mixed / Passive"
    # note: avg revenue differs by <5% between clusters, so no value tier is added to the name
    return base


def segmentation(df):
    cust = customer_table(df)
    X = StandardScaler().fit_transform(cust[FEATURES])

    sel = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        sel.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_),
                    "davies_bouldin": davies_bouldin_score(X, km.labels_)})
    sel = pd.DataFrame(sel).round(4)
    sel.to_csv(TABLES / "kmeans_model_selection.csv", index=False)
    # choose k with best silhouette but require >=4 segments for business usefulness, report both
    best_k_sil = int(sel.loc[sel.silhouette.idxmax(), "k"])
    k = best_k_sil if best_k_sil >= 4 else int(sel[sel.k >= 4].sort_values("silhouette", ascending=False).iloc[0].k)
    print("K selection\n", sel.to_string(index=False), f"\nbest silhouette k={best_k_sil}; chosen k={k}")

    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
    cust["cluster"] = km.labels_
    prof = cust.groupby("cluster")[FEATURES].mean()
    prof["customers"] = cust.groupby("cluster").size()
    prof["share_of_customers"] = prof.customers / len(cust)
    overall = cust[FEATURES].mean()
    prof["segment_name"] = prof.apply(name_segment, axis=1, overall=overall)
    # revenue at risk per cluster (feedback-level negative revenue)
    m = df.merge(cust[["cluster"]], left_on="Customer_ID", right_index=True)
    prof["revenue_at_risk_inr"] = m[m.Is_Negative == 1].groupby("cluster").Customer_Revenue_INR.sum()
    prof = prof.round(3).sort_values("negative_share", ascending=False)
    prof.to_csv(TABLES / "customer_segments_profile.csv")
    cust.to_csv(TABLES / "customer_segment_assignments.csv")
    print("\nSegment profiles\n", prof.to_string())

    # charts
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(sel.k, sel.inertia, marker="o"); ax[0].set(title="Elbow (inertia)", xlabel="k")
    ax[1].plot(sel.k, sel.silhouette, marker="o", color="#c4453a"); ax[1].set(title="Silhouette score", xlabel="k")
    ax[1].axvline(k, ls="--", color="grey")
    fig.tight_layout(); fig.savefig(CHARTS / "07_kmeans_selection.png"); plt.close(fig)

    pcs = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c in sorted(cust.cluster.unique()):
        msk = cust.cluster.values == c
        ax.scatter(pcs[msk, 0], pcs[msk, 1], s=8, alpha=0.6, label=f"{c}: {prof.loc[c, 'segment_name']}")
    ax.set(title=f"Customer segments (K-Means k={k}, PCA projection)", xlabel="PC1", ylabel="PC2")
    ax.legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout(); fig.savefig(CHARTS / "08_customer_segments_pca.png"); plt.close(fig)
    return cust


def association(df):
    # each feedback record = one 'basket' of attribute=value items
    items = pd.concat([
        "Issue=" + df.Issue_Category, "Channel=" + df.Channel, "Region=" + df.Region,
        "Category=" + df.Product_Category, "Source=" + df.Feedback_Source,
        "Resolution=" + df.Resolution_Band.astype(str), "Sentiment=" + df.Reference_Sentiment,
        "Repeat=" + df.Repeat_Purchase_Flag.map({1: "Yes", 0: "No"}),
    ], axis=1)
    basket = pd.get_dummies(items.stack()).groupby(level=0).max().astype(bool)
    freq = apriori(basket, min_support=0.02, use_colnames=True, max_len=3)
    rules = association_rules(freq, metric="lift", min_threshold=1.0)
    targets = {"Sentiment=Negative", "Repeat=No"}
    rules = rules[rules.consequents.apply(lambda s: len(s) == 1 and next(iter(s)) in targets)]
    rules = rules[rules.antecedents.apply(lambda s: not (s & {"Sentiment=Positive", "Sentiment=Neutral", "Sentiment=Negative", "Repeat=Yes", "Repeat=No"}))]
    rules = rules.assign(antecedents=rules.antecedents.apply(lambda s: " & ".join(sorted(s))),
                         consequents=rules.consequents.apply(lambda s: next(iter(s))))
    rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]].round(4)
    rules = rules[rules.support * len(df) >= 50].sort_values(["consequents", "lift"], ascending=[True, False])
    rules.to_csv(TABLES / "association_rules.csv", index=False)
    for c in sorted(targets):
        print(f"\nTop rules -> {c}\n", rules[rules.consequents == c].head(8).to_string(index=False))
    return rules


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_clean.csv")
    segmentation(df)
    association(df)


if __name__ == "__main__":
    main()
