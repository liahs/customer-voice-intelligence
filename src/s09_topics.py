"""Activity 9 - Topic / theme intelligence.

Unsupervised topic discovery (NMF on TF-IDF and LDA on counts) over the cleaned tokens with
opinion words removed, so topics describe WHAT customers talk about rather than HOW they feel.
Discovered topics are validated against the labelled Issue_Category (NMI / ARI / purity),
then topic share and topic negative rate are compared across business segments.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from config import CHARTS, PROCESSED, RANDOM_STATE, TABLES, ensure_dirs

K_RANGE = range(4, 13)
K = 8


def purity(labels_true, labels_pred):
    ct = pd.crosstab(labels_pred, labels_true)
    return ct.max(axis=1).sum() / ct.values.sum()


def label_topics(dist, labels_true):
    """Name each topic after the issue category it most overlaps with (+ its share)."""
    ct = pd.crosstab(dist, labels_true)
    return {t: f"{ct.loc[t].idxmax()} ({ct.loc[t].max() / ct.loc[t].sum():.0%})" for t in ct.index}


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_nlp.csv")
    opinion = set(df.Opinion_Word.str.lower()) | {"disappoint", "satisfy"}
    strip_op = lambda s: " ".join(w for w in s.split() if w not in opinion)
    # Experiment 1: tokens incl. channel/category words. Experiment 2 (final): theme words only.
    corpora = {"exp1_with_entities": df.tokens_with_entities.map(strip_op),
               "exp2_theme_only": df.tokens.map(strip_op)}

    sel, comp = [], []
    for exp, corpus in corpora.items():
        tfidf = TfidfVectorizer(token_pattern=r"[a-z_]+", min_df=5)
        Xt = tfidf.fit_transform(corpus)
        cnt = CountVectorizer(token_pattern=r"[a-z_]+", min_df=5)
        Xc = cnt.fit_transform(corpus)
        # ---- choose k: reconstruction error (NMF) + agreement with issue labels
        print(f"{exp}: vocabulary = {Xt.shape[1]} terms -> {list(tfidf.get_feature_names_out())[:12]}")
        for k in K_RANGE:
            if k > Xt.shape[1]:
                break
            nmf = NMF(n_components=k, random_state=RANDOM_STATE, init="nndsvda", max_iter=500).fit(Xt)
            lab = nmf.transform(Xt).argmax(1)
            sel.append({"experiment": exp, "k": k, "nmf_recon_error": nmf.reconstruction_err_,
                        "nmi_vs_issue": normalized_mutual_info_score(df.Issue_Category, lab),
                        "purity_vs_issue": purity(df.Issue_Category, lab)})
        nmf = NMF(n_components=K, random_state=RANDOM_STATE, init="nndsvda", max_iter=500).fit(Xt)
        lda = LatentDirichletAllocation(n_components=K, random_state=RANDOM_STATE, learning_method="batch").fit(Xc)
        for name, labs in [("NMF (TF-IDF)", nmf.transform(Xt).argmax(1)), ("LDA (counts)", lda.transform(Xc).argmax(1))]:
            comp.append({"experiment": exp, "model": name, "k": K,
                         "NMI_vs_issue": normalized_mutual_info_score(df.Issue_Category, labs),
                         "ARI_vs_issue": adjusted_rand_score(df.Issue_Category, labs),
                         "purity_vs_issue": purity(df.Issue_Category, labs)})
    sel = pd.DataFrame(sel).round(4)
    sel.to_csv(TABLES / "topic_model_k_selection.csv", index=False)
    print(sel.pivot(index="k", columns="experiment", values="nmi_vs_issue").add_prefix("NMI ").to_string())
    comp = pd.DataFrame(comp).round(4)
    comp.to_csv(TABLES / "topic_model_comparison.csv", index=False)
    print("\n", comp.to_string(index=False))

    # final models on the theme-only corpus (variables tfidf/cnt/nmf/lda hold exp2 after the loop)
    Xt, Xc = tfidf.transform(corpora["exp2_theme_only"]), cnt.transform(corpora["exp2_theme_only"])
    W, L = nmf.transform(Xt), lda.transform(Xc)
    df["nmf_topic"], df["lda_topic"] = W.argmax(1), L.argmax(1)

    # top words per NMF topic
    feats = np.array(tfidf.get_feature_names_out())
    names = label_topics(df.nmf_topic, df.Issue_Category)
    topw = pd.DataFrame([{"topic": t, "matched_issue": names[t], "top_terms": ", ".join(feats[np.argsort(nmf.components_[t])[::-1][:6]])}
                         for t in range(K)])
    topw.to_csv(TABLES / "topic_top_terms_nmf.csv", index=False)
    print("\nNMF topics\n", topw.to_string(index=False))
    feats_l = np.array(cnt.get_feature_names_out())
    names_l = label_topics(df.lda_topic, df.Issue_Category)
    topl = pd.DataFrame([{"topic": t, "matched_issue": names_l.get(t, "-"), "top_terms": ", ".join(feats_l[np.argsort(lda.components_[t])[::-1][:6]])}
                         for t in range(K)])
    topl.to_csv(TABLES / "topic_top_terms_lda.csv", index=False)
    print("\nLDA topics\n", topl.to_string(index=False))

    # ---- business view: use NMF topic, named by its dominant issue ----------------------------
    df["Topic"] = df.nmf_topic.map(lambda t: names[t].split(" (")[0])
    biz = df.groupby("Topic").agg(feedback=("Feedback_ID", "count"), negative_rate=("Is_Negative", "mean"),
                                  avg_csat=("CSAT_Score", "mean"), repeat_rate=("Repeat_Purchase_Flag", "mean"),
                                  avg_resolution_h=("Resolution_Time_Hours", "mean"))
    biz["topic_share"] = biz.feedback / len(df)
    biz["negative_volume"] = df[df.Is_Negative == 1].groupby("Topic").size()
    biz["share_of_all_negatives"] = biz.negative_volume / df.Is_Negative.sum()
    biz["revenue_at_risk_inr"] = df[df.Is_Negative == 1].groupby("Topic").Customer_Revenue_INR.sum()
    biz = biz.round(4).sort_values("revenue_at_risk_inr", ascending=False)
    biz.to_csv(TABLES / "topic_business_relevance.csv")
    print("\nTopic business relevance\n", biz.to_string())

    # topic share and negative rate across segments
    for seg in ["Channel", "Region", "Product_Category"]:
        share = pd.crosstab(df[seg], df.Topic, normalize="index").round(4)
        neg = df.pivot_table(index=seg, columns="Topic", values="Is_Negative", aggfunc="mean").round(4)
        share.to_csv(TABLES / f"topic_share_by_{seg.lower()}.csv")
        neg.to_csv(TABLES / f"topic_negative_rate_by_{seg.lower()}.csv")
    # top segment x topic hotspots (min 30 records)
    hs = (df.groupby(["Channel", "Topic"]).agg(n=("Feedback_ID", "count"), negative_rate=("Is_Negative", "mean"),
                                               revenue_at_risk=("Customer_Revenue_INR", lambda s: s[df.loc[s.index, "Is_Negative"] == 1].sum()))
            .query("n >= 30").sort_values("negative_rate", ascending=False).round(4))
    hs.to_csv(TABLES / "topic_channel_hotspots.csv")
    print("\nChannel x Topic hotspots (top 8)\n", hs.head(8).to_string())

    df.to_csv(PROCESSED / "customer_voice_nlp.csv", index=False)

    # charts
    b = biz.sort_values("topic_share")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    ax[0].barh(b.index, b.topic_share * 100, color="#2f6db5"); ax[0].set(title="Topic share (%)")
    ax[1].barh(b.index, b.negative_rate * 100, color="#c4453a"); ax[1].set(title="Negative rate within topic (%)")
    ax[1].axvline(df.Is_Negative.mean() * 100, ls="--", color="grey")
    fig.suptitle("Discovered topics (NMF, k=8): prevalence vs negativity", fontweight="bold")
    fig.tight_layout(); fig.savefig(CHARTS / "10_topic_share_negativity.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for exp, g in sel.groupby("experiment"):
        ax.plot(g.k, g.nmi_vs_issue, marker="o", label=f"NMI vs issue - {exp}")
    ax.axvline(K, ls="--", color="grey"); ax.set(xlabel="k topics", title="Topic count selection (NMF)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(CHARTS / "11_topic_k_selection.png"); plt.close(fig)


if __name__ == "__main__":
    main()
