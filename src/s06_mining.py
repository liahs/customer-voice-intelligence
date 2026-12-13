"""Activity 6 - Data mining.

(a) K-Means customer segmentation on customer-level behaviour + experience features,
    k chosen by silhouette score.
(b) Association rule mining (Apriori) over feedback 'baskets' of attributes, targeting
    rules whose consequent is Negative sentiment or No repeat purchase.
"""
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from config import PROCESSED, RANDOM_STATE, TABLES, ensure_dirs
from plotting import RED, REF_GREY, plt, save_chart

FEATURES = ["avg_rating", "avg_csat", "avg_resolution_h", "negative_share", "repeat_rate",
            "avg_revenue", "avg_orders", "feedback_count"]
K_RANGE = range(2, 9)
MIN_SEGMENTS = 4             # fewer segments are not useful for the business, even if silhouette prefers them
APRIORI_MIN_SUPPORT = 0.02   # share of records
MIN_RULE_RECORDS = 50        # a reported rule must cover at least this many records
RULE_TARGETS = {"Sentiment=Negative", "Repeat=No"}
OUTCOME_ITEMS = {"Sentiment=Positive", "Sentiment=Neutral", "Sentiment=Negative", "Repeat=Yes", "Repeat=No"}


def customer_table(df):
    """One row per customer: averages of the experience and behaviour features."""
    return df.groupby("Customer_ID").agg(
        avg_rating=("Rating", "mean"), avg_csat=("CSAT_Score", "mean"),
        avg_resolution_h=("Resolution_Time_Hours", "mean"), negative_share=("Is_Negative", "mean"),
        repeat_rate=("Repeat_Purchase_Flag", "mean"), avg_revenue=("Customer_Revenue_INR", "mean"),
        avg_orders=("Order_Count", "mean"), feedback_count=("Feedback_ID", "count"),
    )


def name_segment(row, overall):
    """Business name for a cluster, from its centroid relative to the overall average."""
    if row.negative_share >= 0.5 and row.repeat_rate < overall.repeat_rate:
        return "At-Risk Detractors"
    if row.negative_share < 0.1 and row.repeat_rate < overall.repeat_rate - 0.2:
        return "Satisfied Non-Returners"
    if row.avg_csat >= overall.avg_csat + 0.5 and row.repeat_rate >= overall.repeat_rate:
        return "Loyal Promoters"
    # avg revenue differs by <5% between clusters, so no value tier is added to the name
    return "Mixed / Passive"


def kmeans(k, X):
    return KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)


def choose_k(X):
    """Score k = 2..8; take the best silhouette among k >= MIN_SEGMENTS (the overall best is reported too).

    Returns the selection table, the chosen k and its fitted model.
    """
    sel, models = [], {}
    for k in K_RANGE:
        km = models[k] = kmeans(k, X)
        sel.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_),
                    "davies_bouldin": davies_bouldin_score(X, km.labels_)})
    sel = pd.DataFrame(sel).round(4)
    sel.to_csv(TABLES / "kmeans_model_selection.csv", index=False)
    best_k_sil = int(sel.loc[sel.silhouette.idxmax(), "k"])
    eligible = sel[sel.k >= MIN_SEGMENTS]
    k = int(eligible.loc[eligible.silhouette.idxmax(), "k"])
    print("K selection\n", sel.to_string(index=False), f"\nbest silhouette k={best_k_sil}; chosen k={k}")
    return sel, k, models[k]


def segment_profiles(df, cust):
    """Cluster centroids with size, business name and revenue at risk."""
    prof = cust.groupby("cluster")[FEATURES].mean()
    prof["customers"] = cust.groupby("cluster").size()
    prof["share_of_customers"] = prof.customers / len(cust)
    prof["segment_name"] = prof.apply(name_segment, axis=1, overall=cust[FEATURES].mean())
    # revenue at risk per cluster (feedback-level negative revenue)
    m = df.merge(cust[["cluster"]], left_on="Customer_ID", right_index=True)
    prof["revenue_at_risk_inr"] = m[m.Is_Negative == 1].groupby("cluster").Customer_Revenue_INR.sum()
    return prof.round(3).sort_values("negative_share", ascending=False)


def plot_k_selection(sel, k):
    """Chart 7: elbow and silhouette curves, chosen k marked."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(sel.k, sel.inertia, marker="o")
    ax[0].set(title="Elbow (inertia)", xlabel="k")
    ax[1].plot(sel.k, sel.silhouette, marker="o", color=RED)
    ax[1].set(title="Silhouette score", xlabel="k")
    ax[1].axvline(k, ls="--", color=REF_GREY)
    save_chart(fig, "07_kmeans_selection.png")


def plot_segments(X, cust, prof, k):
    """Chart 8: customers in the first two principal components, coloured by segment."""
    pcs = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c in sorted(cust.cluster.unique()):
        msk = cust.cluster.values == c
        ax.scatter(pcs[msk, 0], pcs[msk, 1], s=8, alpha=0.6, label=f"{c}: {prof.loc[c, 'segment_name']}")
    ax.set(title=f"Customer segments (K-Means k={k}, PCA projection)", xlabel="PC1", ylabel="PC2")
    ax.legend(fontsize=7, frameon=False, loc="best")
    save_chart(fig, "08_customer_segments_pca.png")


def segmentation(df):
    """(a) K-Means customer segmentation on standardised customer-level features."""
    cust = customer_table(df)
    X = StandardScaler().fit_transform(cust[FEATURES])
    sel, k, model = choose_k(X)
    cust["cluster"] = model.labels_
    prof = segment_profiles(df, cust)
    prof.to_csv(TABLES / "customer_segments_profile.csv")
    cust.to_csv(TABLES / "customer_segment_assignments.csv")
    print("\nSegment profiles\n", prof.to_string())
    plot_k_selection(sel, k)
    plot_segments(X, cust, prof, k)
    return cust


def association(df):
    """(b) Apriori rules whose consequent is negative sentiment or no repeat purchase.

    Each feedback record is one 'basket' of attribute=value items.
    """
    items = pd.concat([
        "Issue=" + df.Issue_Category, "Channel=" + df.Channel, "Region=" + df.Region,
        "Category=" + df.Product_Category, "Source=" + df.Feedback_Source,
        "Resolution=" + df.Resolution_Band.astype(str), "Sentiment=" + df.Reference_Sentiment,
        "Repeat=" + df.Repeat_Purchase_Flag.map({1: "Yes", 0: "No"}),
    ], axis=1)
    basket = pd.get_dummies(items.stack()).groupby(level=0).max().astype(bool)
    freq = apriori(basket, min_support=APRIORI_MIN_SUPPORT, use_colnames=True, max_len=3)
    rules = association_rules(freq, metric="lift", min_threshold=1.0)
    # keep one-item outcome consequents, and antecedents made only of attributes (no outcomes)
    rules = rules[rules.consequents.apply(lambda s: len(s) == 1 and next(iter(s)) in RULE_TARGETS)]
    rules = rules[rules.antecedents.apply(lambda s: not (s & OUTCOME_ITEMS))]
    rules = rules.assign(antecedents=rules.antecedents.apply(lambda s: " & ".join(sorted(s))),
                         consequents=rules.consequents.apply(lambda s: next(iter(s))))
    rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]].round(4)
    rules = rules[rules.support * len(df) >= MIN_RULE_RECORDS]
    rules = rules.sort_values(["consequents", "lift"], ascending=[True, False])
    rules.to_csv(TABLES / "association_rules.csv", index=False)
    for c in sorted(RULE_TARGETS):
        print(f"\nTop rules -> {c}\n", rules[rules.consequents == c].head(8).to_string(index=False))
    return rules


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_clean.csv")
    segmentation(df)
    association(df)


if __name__ == "__main__":
    main()
