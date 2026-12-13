"""Activity 9 - Topic / theme intelligence.

Unsupervised topic discovery (NMF on TF-IDF and LDA on counts) over the cleaned tokens with
opinion words removed, so topics describe WHAT customers talk about rather than HOW they feel.
Discovered topics are validated against the labelled Issue_Category (NMI / ARI / purity),
then topic share and topic negative rate are compared across business segments.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from config import PROCESSED, RANDOM_STATE, TABLES, ensure_dirs
from plotting import BLUE, RED, REF_GREY, plt, save_chart
from s07_nlp_preprocess import TOKEN_PATTERN, opinion_lemmas

K_RANGE = range(4, 13)
K = 8                      # final number of topics
MIN_DF = 5                 # a term must appear in at least 5 comments
TOP_TERMS = 6
MIN_HOTSPOT_RECORDS = 30
FINAL_CORPUS = "exp2_theme_only"


def purity(labels_true, labels_pred):
    """Share of records whose topic's majority issue matches their own issue."""
    ct = pd.crosstab(labels_pred, labels_true)
    return ct.max(axis=1).sum() / ct.values.sum()


def label_topics(dist, labels_true):
    """Name each topic after the issue category it most overlaps with (+ its share)."""
    ct = pd.crosstab(dist, labels_true)
    return {t: f"{ct.loc[t].idxmax()} ({ct.loc[t].max() / ct.loc[t].sum():.0%})" for t in ct.index}


def nmf_model(k):
    return NMF(n_components=k, random_state=RANDOM_STATE, init="nndsvda", max_iter=500)


def agreement(issue, labs):
    """How well topic assignments recover the labelled issue categories."""
    return {"NMI_vs_issue": normalized_mutual_info_score(issue, labs),
            "ARI_vs_issue": adjusted_rand_score(issue, labs),
            "purity_vs_issue": purity(issue, labs)}


def build_corpora(df):
    """Two corpora with opinion words removed, so topics describe WHAT customers talk about.

    Experiment 1 keeps channel/category words; experiment 2 (final) keeps theme words only.
    """
    opinion = opinion_lemmas(df.Opinion_Word.str.lower())

    def strip_opinion(s):
        return " ".join(w for w in s.split() if w not in opinion)

    return {"exp1_with_entities": df.tokens_with_entities.map(strip_opinion),
            FINAL_CORPUS: df.tokens.map(strip_opinion)}


def run_experiments(df, corpora):
    """For each corpus: scan k for NMF, then fit NMF and LDA at k = K and score both against the issues."""
    sel, comp = [], []
    for exp, corpus in corpora.items():
        tfidf = TfidfVectorizer(token_pattern=TOKEN_PATTERN, min_df=MIN_DF)
        Xt = tfidf.fit_transform(corpus)
        cnt = CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=MIN_DF)
        Xc = cnt.fit_transform(corpus)
        print(f"{exp}: vocabulary = {Xt.shape[1]} terms -> {list(tfidf.get_feature_names_out())[:12]}")

        # choose k: reconstruction error (NMF) + agreement with issue labels
        for k in K_RANGE:
            if k > Xt.shape[1]:
                break
            nmf = nmf_model(k).fit(Xt)
            lab = nmf.transform(Xt).argmax(1)
            sel.append({"experiment": exp, "k": k, "nmf_recon_error": nmf.reconstruction_err_,
                        "nmi_vs_issue": normalized_mutual_info_score(df.Issue_Category, lab),
                        "purity_vs_issue": purity(df.Issue_Category, lab)})

        nmf = nmf_model(K).fit(Xt)
        lda = LatentDirichletAllocation(n_components=K, random_state=RANDOM_STATE, learning_method="batch").fit(Xc)
        final_labels = [("NMF (TF-IDF)", nmf.transform(Xt).argmax(1)), ("LDA (counts)", lda.transform(Xc).argmax(1))]
        for name, labs in final_labels:
            comp.append({"experiment": exp, "model": name, "k": K, **agreement(df.Issue_Category, labs)})
        if exp == FINAL_CORPUS:
            final = (tfidf, cnt, nmf, lda)

    sel = pd.DataFrame(sel).round(4)
    sel.to_csv(TABLES / "topic_model_k_selection.csv", index=False)
    print(sel.pivot(index="k", columns="experiment", values="nmi_vs_issue").add_prefix("NMI ").to_string())
    comp = pd.DataFrame(comp).round(4)
    comp.to_csv(TABLES / "topic_model_comparison.csv", index=False)
    print("\n", comp.to_string(index=False))
    return sel, final


def top_terms_table(model, vectorizer, names):
    """Top terms per topic, with the issue each topic matches."""
    feats = np.array(vectorizer.get_feature_names_out())
    return pd.DataFrame([{"topic": t, "matched_issue": names.get(t, "-"),
                          "top_terms": ", ".join(feats[np.argsort(model.components_[t])[::-1][:TOP_TERMS]])}
                         for t in range(K)])


def assign_topics(df, corpus, final):
    """Final topics on the theme-only corpus; the business view uses the NMF topic named by its issue."""
    tfidf, cnt, nmf, lda = final
    df["nmf_topic"] = nmf.transform(tfidf.transform(corpus)).argmax(1)
    df["lda_topic"] = lda.transform(cnt.transform(corpus)).argmax(1)

    names = label_topics(df.nmf_topic, df.Issue_Category)
    topw = top_terms_table(nmf, tfidf, names)
    topw.to_csv(TABLES / "topic_top_terms_nmf.csv", index=False)
    print("\nNMF topics\n", topw.to_string(index=False))
    topl = top_terms_table(lda, cnt, label_topics(df.lda_topic, df.Issue_Category))
    topl.to_csv(TABLES / "topic_top_terms_lda.csv", index=False)
    print("\nLDA topics\n", topl.to_string(index=False))

    df["Topic"] = df.nmf_topic.map(lambda t: names[t].split(" (")[0])


def topic_relevance(df):
    """Share, negativity, CSAT, repeat rate and revenue at risk per topic."""
    negative = df[df.Is_Negative == 1]
    biz = df.groupby("Topic").agg(feedback=("Feedback_ID", "count"), negative_rate=("Is_Negative", "mean"),
                                  avg_csat=("CSAT_Score", "mean"), repeat_rate=("Repeat_Purchase_Flag", "mean"),
                                  avg_resolution_h=("Resolution_Time_Hours", "mean"))
    biz["topic_share"] = biz.feedback / len(df)
    biz["negative_volume"] = negative.groupby("Topic").size()
    biz["share_of_all_negatives"] = biz.negative_volume / df.Is_Negative.sum()
    biz["revenue_at_risk_inr"] = negative.groupby("Topic").Customer_Revenue_INR.sum()
    biz = biz.round(4).sort_values("revenue_at_risk_inr", ascending=False)
    biz.to_csv(TABLES / "topic_business_relevance.csv")
    print("\nTopic business relevance\n", biz.to_string())
    return biz


def topics_by_segment(df):
    """Topic share and topic negative rate across channels, regions and categories, plus channel hotspots."""
    for seg in ["Channel", "Region", "Product_Category"]:
        share = pd.crosstab(df[seg], df.Topic, normalize="index").round(4)
        neg = df.pivot_table(index=seg, columns="Topic", values="Is_Negative", aggfunc="mean").round(4)
        share.to_csv(TABLES / f"topic_share_by_{seg.lower()}.csv")
        neg.to_csv(TABLES / f"topic_negative_rate_by_{seg.lower()}.csv")

    def negative_revenue(s):
        return s[df.loc[s.index, "Is_Negative"] == 1].sum()

    hs = (df.groupby(["Channel", "Topic"])
            .agg(n=("Feedback_ID", "count"), negative_rate=("Is_Negative", "mean"),
                 revenue_at_risk=("Customer_Revenue_INR", negative_revenue))
            .query(f"n >= {MIN_HOTSPOT_RECORDS}").sort_values("negative_rate", ascending=False).round(4))
    hs.to_csv(TABLES / "topic_channel_hotspots.csv")
    print("\nChannel x Topic hotspots (top 8)\n", hs.head(8).to_string())


def plot_topics(df, biz):
    """Chart 10: topic prevalence vs negativity."""
    b = biz.sort_values("topic_share")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    ax[0].barh(b.index, b.topic_share * 100, color=BLUE)
    ax[0].set(title="Topic share (%)")
    ax[1].barh(b.index, b.negative_rate * 100, color=RED)
    ax[1].set(title="Negative rate within topic (%)")
    ax[1].axvline(df.Is_Negative.mean() * 100, ls="--", color=REF_GREY)
    fig.suptitle("Discovered topics (NMF, k=8): prevalence vs negativity", fontweight="bold")
    save_chart(fig, "10_topic_share_negativity.png")


def plot_k_selection(sel):
    """Chart 11: agreement with the issue labels as k varies, for both corpora."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for exp, g in sel.groupby("experiment"):
        ax.plot(g.k, g.nmi_vs_issue, marker="o", label=f"NMI vs issue - {exp}")
    ax.axvline(K, ls="--", color=REF_GREY)
    ax.set(xlabel="k topics", title="Topic count selection (NMF)")
    ax.legend(frameon=False)
    save_chart(fig, "11_topic_k_selection.png")


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_nlp.csv")
    corpora = build_corpora(df)
    sel, final = run_experiments(df, corpora)
    assign_topics(df, corpora[FINAL_CORPUS], final)
    biz = topic_relevance(df)
    topics_by_segment(df)
    df.to_csv(PROCESSED / "customer_voice_nlp.csv", index=False)
    plot_topics(df, biz)
    plot_k_selection(sel)


if __name__ == "__main__":
    main()
