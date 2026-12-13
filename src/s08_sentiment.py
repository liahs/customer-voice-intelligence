"""Activity 8 - Sentiment analysis: build, evaluate, stress-test.

Approaches compared against Reference_Sentiment:
  A. Lexicon baseline (hand-written 40-word opinion list, no training; covers the template's polar words)
  A3. VADER (published lexicon, Hutto & Gilbert 2014), on raw comments and on cleaned tokens
  B. TF-IDF + Multinomial Naive Bayes
  C. TF-IDF + Logistic Regression (multinomial)
  D. TF-IDF + Linear SVM
Protocol: stratified 80/20 hold-out + stratified 5-fold CV on the training set (macro-F1).
Rating is deliberately NOT used as a feature (labels are derived from it -> leakage).
Robustness tests: opinion-word masking; label determinism of opinion words.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, confusion_matrix,
                             f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import CHARTS, MODELS, PROCESSED, RANDOM_STATE, TABLES, ensure_dirs

LABELS = ["Negative", "Neutral", "Positive"]

# Hand-written opinion lexicon (common English sentiment words). Note: written after seeing the data, it
# contains every positive/negative template opinion word, so its in-domain score is 1.00 by construction.
# VADER below is the independent, published comparison.
POS_LEX = {"good", "great", "excellent", "amazing", "awesome", "fast", "quick", "easy", "smooth", "helpful",
           "satisfy", "satisfied", "happy", "love", "perfect", "nice", "friendly", "reliable", "best", "wonderful"}
NEG_LEX = {"bad", "poor", "terrible", "awful", "slow", "late", "broken", "damaged", "confusing", "unhelpful",
           "disappoint", "disappointed", "rude", "worst", "hate", "difficult", "expensive", "delayed", "faulty", "useless"}


def lexicon_predict(tokens: str) -> str:
    toks = tokens.split()
    score = sum(w in POS_LEX for w in toks) - sum(w in NEG_LEX for w in toks)
    return "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"


_VADER = SentimentIntensityAnalyzer()


def vader_predict(text: str) -> str:
    """VADER compound score with the authors' standard thresholds (>= 0.05 Positive, <= -0.05 Negative)."""
    c = _VADER.polarity_scores(text)["compound"]
    return "Positive" if c >= 0.05 else "Negative" if c <= -0.05 else "Neutral"


NEG_CUES = {"not", "no", "never", "nor", "cannot", "wasn", "isn", "didn", "don", "doesn", "nothing", "nobody"}


def lexicon_predict_negation(tokens: str, window: int = 3) -> str:
    """Lexicon + negation scope: a cue flips the polarity of opinion words in the next `window` tokens."""
    score, flip_left = 0, 0
    for w in tokens.split():
        if w in NEG_CUES:
            flip_left = window
            continue
        pol = (w in POS_LEX) - (w in NEG_LEX)
        score += -pol if flip_left else pol
        flip_left = max(0, flip_left - 1)
    return "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"


def metrics_row(name, y_true, y_pred, cv=None):
    return {"model": name, "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
            "cohen_kappa": cohen_kappa_score(y_true, y_pred),
            "cv5_macro_f1_mean": cv.mean() if cv is not None else None,
            "cv5_macro_f1_std": cv.std() if cv is not None else None}


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_nlp.csv")
    X, y = df.tokens, df.Reference_Sentiment
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(X, y, df.index, test_size=0.2, stratify=y,
                                                              random_state=RANDOM_STATE)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    vec = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"[a-z_]+")

    results, reports, preds = [], {}, {}

    # A. Lexicon
    p = X_te.map(lexicon_predict)
    results.append(metrics_row("A. Lexicon baseline", y_te, p))
    reports["A. Lexicon baseline"] = classification_report(y_te, p, labels=LABELS, output_dict=True, zero_division=0)
    preds["A. Lexicon baseline"] = p
    df["lexicon_sentiment"] = X.map(lexicon_predict)

    results.append(metrics_row("A2. Lexicon + negation scope", y_te, X_te.map(lexicon_predict_negation)))

    # A3. VADER (published lexicon): raw comment text (its intended input) and cleaned tokens
    p = df.loc[idx_te, "Feedback_Text"].map(vader_predict)
    p.index = X_te.index
    results.append(metrics_row("A3. VADER on raw comments", y_te, p))
    reports["A3. VADER on raw comments"] = classification_report(y_te, p, labels=LABELS, output_dict=True, zero_division=0)
    results.append(metrics_row("A3b. VADER on cleaned tokens", y_te, X_te.map(vader_predict)))
    df["vader_sentiment"] = df.Feedback_Text.map(vader_predict)

    # Majority-class reference
    maj = pd.Series(y_tr.mode()[0], index=y_te.index)
    results.append(metrics_row("Majority-class reference", y_te, maj))

    models = {
        "B. TF-IDF + Naive Bayes": MultinomialNB(),
        "C. TF-IDF + Logistic Regression": LogisticRegression(max_iter=2000, C=1.0),
        "D. TF-IDF + Linear SVM": LinearSVC(C=1.0),
    }
    fitted = {}
    for name, clf in models.items():
        pipe = make_pipeline(vec(), clf)
        cvs = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro")
        pipe.fit(X_tr, y_tr)
        p = pipe.predict(X_te)
        results.append(metrics_row(name, y_te, p, cvs))
        reports[name] = classification_report(y_te, p, labels=LABELS, output_dict=True, zero_division=0)
        preds[name] = p
        fitted[name] = pipe

    # --- Robustness 1: mask the opinion word -> only issue tokens remain ------------------------
    opinion_words = set(df.Opinion_Word.str.lower().map(lambda w: {"disappointed": "disappoint", "satisfied": "satisfy"}.get(w, w)))
    mask = lambda s: " ".join(w for w in s.split() if w not in opinion_words) or "empty"
    pipe = make_pipeline(vec(), LogisticRegression(max_iter=2000))
    pipe.fit(X_tr.map(mask), y_tr)
    p = pipe.predict(X_te.map(mask))
    results.append(metrics_row("Stress test: LR with opinion word masked", y_te, p))

    res = pd.DataFrame(results).round(4)
    res.to_csv(TABLES / "sentiment_model_comparison.csv", index=False)
    print(res.to_string(index=False))

    # per-class report for the chosen model
    best = "C. TF-IDF + Logistic Regression"
    rep = pd.DataFrame(reports[best]).T.round(4)
    rep.to_csv(TABLES / "sentiment_best_model_classification_report.csv")
    lex = pd.DataFrame(reports["A. Lexicon baseline"]).T.round(4)
    lex.to_csv(TABLES / "sentiment_lexicon_classification_report.csv")
    print(f"\n{best} classification report\n", rep.to_string())
    print("\nLexicon classification report\n", lex.to_string())

    # --- Robustness 2: does each opinion word map to exactly one label? -------------------------
    det = pd.crosstab(df.Opinion_Word.str.lower(), df.Reference_Sentiment)
    det["labels_used"] = (det[LABELS] > 0).sum(axis=1)
    det.to_csv(TABLES / "opinion_word_label_determinism.csv")
    print("\nOpinion word -> label table\n", det.to_string())

    # Lexicon errors (where it disagrees with reference) for error analysis
    err = df.loc[df.lexicon_sentiment != df.Reference_Sentiment, ["Feedback_ID", "Feedback_Text", "Reference_Sentiment", "lexicon_sentiment"]]
    err.to_csv(TABLES / "sentiment_lexicon_errors.csv", index=False)
    print(f"\nLexicon disagreements on full data: {len(err)} of {len(df)}; by opinion word:")
    print(df.loc[err.index, "Opinion_Word"].value_counts().to_string())

    # top LR coefficients (explainability)
    lr = fitted[best]
    v, m = lr.named_steps["tfidfvectorizer"], lr.named_steps["logisticregression"]
    feats = np.array(v.get_feature_names_out())
    coefs = {c: list(feats[np.argsort(m.coef_[i])[::-1][:6]]) for i, c in enumerate(m.classes_)}
    json.dump(coefs, open(MODELS / "lr_top_features.json", "w"), indent=2)
    print("\nTop LR features per class:", json.dumps(coefs))

    # confusion matrices chart
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, name in zip(axes, ["A. Lexicon baseline", best]):
        cm = confusion_matrix(y_te, preds[name], labels=LABELS)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(title=name, xlabel="Predicted", ylabel="Reference")
    fig.suptitle("Sentiment confusion matrices (20% hold-out, n=480)", fontweight="bold")
    fig.tight_layout(); fig.savefig(CHARTS / "09_sentiment_confusion_matrices.png"); plt.close(fig)

    # predicted sentiment for all rows (model trained on train split only -> predictions on full set for downstream)
    df["predicted_sentiment"] = fitted[best].predict(X)
    df["in_test_split"] = df.index.isin(idx_te)
    df.to_csv(PROCESSED / "customer_voice_nlp.csv", index=False)


if __name__ == "__main__":
    main()


def challenge_set():
    """Out-of-distribution check: realistic phrasing the templated training data never contains."""
    from config import RAW
    from s07_nlp_preprocess import preprocess
    df = pd.read_csv(PROCESSED / "customer_voice_nlp.csv")
    ch = pd.read_csv(RAW / "sentiment_challenge_set.csv")
    ch["tokens"] = ch.text.map(lambda t: " ".join(preprocess(t)) or "empty")
    clfs = {"nb": MultinomialNB(), "lr": LogisticRegression(max_iter=2000), "svm": LinearSVC(C=1.0)}
    for key, clf in clfs.items():
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"[a-z_]+"),
                             clf).fit(df.tokens, df.Reference_Sentiment)
        ch[f"{key}_pred"] = pipe.predict(ch.tokens)
    ch["lexicon_pred"] = ch.tokens.map(lexicon_predict)
    ch["vader_pred"] = ch.text.map(vader_predict)
    ch["vader_tok_pred"] = ch.tokens.map(vader_predict)
    ch["lexicon_neg_pred"] = ch.tokens.map(lexicon_predict_negation)
    ch["lexicon_neg_correct"] = ch.lexicon_neg_pred == ch.expected_sentiment
    ch["lexicon_correct"] = ch.lexicon_pred == ch.expected_sentiment
    for key in [*clfs, "vader", "vader_tok"]:
        ch[f"{key}_correct"] = ch[f"{key}_pred"] == ch.expected_sentiment
    ch.to_csv(TABLES / "sentiment_challenge_results.csv", index=False)
    summ = ch.groupby("phenomenon")[["lexicon_correct", "lr_correct"]].mean().round(2)
    print("\nCHALLENGE SET (n=%d): lexicon acc=%.2f  lexicon+negation acc=%.2f  NB acc=%.2f  LR acc=%.2f  SVM acc=%.2f" % (
        len(ch), ch.lexicon_correct.mean(), ch.lexicon_neg_correct.mean(), ch.nb_correct.mean(), ch.lr_correct.mean(),
        ch.svm_correct.mean()))
    print(ch[["text", "phenomenon", "expected_sentiment", "lexicon_pred", "lexicon_neg_pred", "nb_pred", "lr_pred",
              "svm_pred"]].to_string(index=False))
    pd.DataFrame([{"model": "Challenge set: A. Lexicon", "accuracy": ch.lexicon_correct.mean(),
                   "macro_f1": f1_score(ch.expected_sentiment, ch.lexicon_pred, average="macro")},
                  {"model": "Challenge set: A2. Lexicon + negation", "accuracy": ch.lexicon_neg_correct.mean(),
                   "macro_f1": f1_score(ch.expected_sentiment, ch.lexicon_neg_pred, average="macro")},
                  *[{"model": f"Challenge set: {label}", "accuracy": ch[f"{key}_correct"].mean(),
                     "macro_f1": f1_score(ch.expected_sentiment, ch[f"{key}_pred"], average="macro")}
                    for key, label in [("vader", "A3. VADER on raw comments"), ("vader_tok", "A3b. VADER on cleaned tokens"),
                                       ("nb", "B. TF-IDF + NB"), ("lr", "C. TF-IDF + LR"), ("svm", "D. TF-IDF + SVM")]]]).round(4) \
        .to_csv(TABLES / "sentiment_challenge_summary.csv", index=False)


if __name__ == "__main__":
    challenge_set()
