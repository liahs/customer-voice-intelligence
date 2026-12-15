"""Activity 8 - Sentiment analysis: build, evaluate, stress-test.

Approaches compared against Reference_Sentiment:
  A. Lexicon baseline (hand-written 40-word opinion list, no training; covers the template's polar words)
  A3. VADER (published lexicon, Hutto & Gilbert 2014), on raw comments and on cleaned tokens
  B. TF-IDF + Multinomial Naive Bayes
  C. TF-IDF + Logistic Regression (multinomial)
  D. TF-IDF + Linear SVM
Protocol: stratified 80/20 hold-out + stratified 5-fold CV on the training set (macro-F1).
Rating is deliberately NOT used as a feature (labels are derived from it -> leakage).
Robustness tests: opinion-word masking; label determinism of opinion words; an out-of-distribution
challenge set (challenge_set below).
"""
import json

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

from config import CV_FOLDS, MODELS, PROCESSED, RANDOM_STATE, RAW, TABLES, ensure_dirs
from config import SENTIMENT_LABELS as LABELS
from plotting import plt, save_chart
from s07_nlp_preprocess import TOKEN_PATTERN, opinion_lemmas, preprocess

TEST_SIZE = 0.2
VADER_THRESHOLD = 0.05     # the VADER authors' standard cut-off on the compound score
NEGATION_WINDOW = 3        # tokens after a negation cue whose polarity is flipped
BEST_MODEL = "C. TF-IDF + Logistic Regression"
LEXICON = "A. Lexicon baseline"

# Hand-written opinion lexicon (common English sentiment words). Note: written after seeing the data, it
# contains every positive/negative template opinion word, so its in-domain score is 1.00 by construction.
# VADER below is the independent, published comparison.
POS_LEX = {"good", "great", "excellent", "amazing", "awesome", "fast", "quick", "easy", "smooth", "helpful",
           "satisfy", "satisfied", "happy", "love", "perfect", "nice", "friendly", "reliable", "best", "wonderful"}
NEG_LEX = {"bad", "poor", "terrible", "awful", "slow", "late", "broken", "damaged", "confusing", "unhelpful",
           "disappoint", "disappointed", "rude", "worst", "hate", "difficult", "expensive", "delayed", "faulty",
           "useless"}
NEG_CUES = {"not", "no", "never", "nor", "cannot", "wasn", "isn", "didn", "don", "doesn", "nothing", "nobody"}

_VADER = SentimentIntensityAnalyzer()


def label_from_score(score, threshold=0):
    """Map a polarity score to a label: above +threshold Positive, below -threshold Negative."""
    return "Positive" if score > threshold else "Negative" if score < -threshold else "Neutral"


def lexicon_predict(tokens: str) -> str:
    """Count positive minus negative lexicon words."""
    toks = tokens.split()
    return label_from_score(sum(w in POS_LEX for w in toks) - sum(w in NEG_LEX for w in toks))


def lexicon_predict_negation(tokens: str, window: int = NEGATION_WINDOW) -> str:
    """Lexicon + negation scope: a cue flips the polarity of opinion words in the next `window` tokens."""
    score, flip_left = 0, 0
    for w in tokens.split():
        if w in NEG_CUES:
            flip_left = window
            continue
        pol = (w in POS_LEX) - (w in NEG_LEX)
        score += -pol if flip_left else pol
        flip_left = max(0, flip_left - 1)
    return label_from_score(score)


def vader_predict(text: str) -> str:
    """VADER compound score with the authors' standard thresholds (>= 0.05 Positive, <= -0.05 Negative)."""
    c = _VADER.polarity_scores(text)["compound"]
    return "Positive" if c >= VADER_THRESHOLD else "Negative" if c <= -VADER_THRESHOLD else "Neutral"


def tfidf():
    """TF-IDF on uni- and bi-grams of the cleaned tokens (underscores join multi-word phrases)."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=TOKEN_PATTERN)


def classifiers():
    """The three trained models, keyed by their report labels."""
    return {
        "B. TF-IDF + Naive Bayes": MultinomialNB(),
        BEST_MODEL: LogisticRegression(max_iter=2000, C=1.0),
        "D. TF-IDF + Linear SVM": LinearSVC(C=1.0),
    }


def metrics_row(name, y_true, y_pred, cv=None):
    """One row of the model comparison table."""
    return {"model": name, "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
            "cohen_kappa": cohen_kappa_score(y_true, y_pred),
            "cv5_macro_f1_mean": cv.mean() if cv is not None else None,
            "cv5_macro_f1_std": cv.std() if cv is not None else None}


def class_report(y_true, y_pred):
    """Per-class precision/recall/F1 as a table."""
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return pd.DataFrame(report).T.round(4)


def evaluate_lexicons(df, X_te, y_te):
    """A/A2: hand-written lexicon (with and without negation); A3: VADER on raw text and on tokens.

    Returns the comparison rows and the lexicon's hold-out predictions.
    """
    lexicon_pred = X_te.map(lexicon_predict)
    vader_raw = df.loc[X_te.index, "Feedback_Text"].map(vader_predict)   # VADER's intended input
    rows = [metrics_row(LEXICON, y_te, lexicon_pred),
            metrics_row("A2. Lexicon + negation scope", y_te, X_te.map(lexicon_predict_negation)),
            metrics_row("A3. VADER on raw comments", y_te, vader_raw),
            metrics_row("A3b. VADER on cleaned tokens", y_te, X_te.map(vader_predict))]
    df["lexicon_sentiment"] = df.tokens.map(lexicon_predict)
    df["vader_sentiment"] = df.Feedback_Text.map(vader_predict)
    return rows, lexicon_pred


def evaluate_trained(X_tr, X_te, y_tr, y_te):
    """B-D: TF-IDF models with 5-fold CV on the training split and a hold-out evaluation.

    Returns the comparison rows and the fitted pipelines.
    """
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, clf in classifiers().items():
        pipe = make_pipeline(tfidf(), clf)
        cvs = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro")
        pipe.fit(X_tr, y_tr)
        rows.append(metrics_row(name, y_te, pipe.predict(X_te), cvs))
        fitted[name] = pipe
    return rows, fitted


def masking_test(df, X_tr, X_te, y_tr, y_te):
    """Robustness 1: remove the opinion word and retrain -> only issue tokens remain."""
    opinion_words = opinion_lemmas(df.Opinion_Word.str.lower())

    def mask(s):
        return " ".join(w for w in s.split() if w not in opinion_words) or "empty"

    pipe = make_pipeline(tfidf(), LogisticRegression(max_iter=2000))
    pipe.fit(X_tr.map(mask), y_tr)
    return metrics_row("Stress test: LR with opinion word masked", y_te, pipe.predict(X_te.map(mask)))


def save_reports(y_te, preds):
    """Per-class precision/recall/F1 for the chosen model and the lexicon."""
    rep = class_report(y_te, preds[BEST_MODEL])
    rep.to_csv(TABLES / "sentiment_best_model_classification_report.csv")
    lex = class_report(y_te, preds[LEXICON])
    lex.to_csv(TABLES / "sentiment_lexicon_classification_report.csv")
    print(f"\n{BEST_MODEL} classification report\n", rep.to_string())
    print("\nLexicon classification report\n", lex.to_string())


def opinion_word_determinism(df):
    """Robustness 2: does each opinion word map to exactly one label?"""
    det = pd.crosstab(df.Opinion_Word.str.lower(), df.Reference_Sentiment)
    det["labels_used"] = (det[LABELS] > 0).sum(axis=1)
    det.to_csv(TABLES / "opinion_word_label_determinism.csv")
    print("\nOpinion word -> label table\n", det.to_string())


def lexicon_errors(df):
    """Records where the lexicon disagrees with the reference label (record-level, kept local)."""
    cols = ["Feedback_ID", "Feedback_Text", "Reference_Sentiment", "lexicon_sentiment"]
    err = df.loc[df.lexicon_sentiment != df.Reference_Sentiment, cols]
    err.to_csv(TABLES / "sentiment_lexicon_errors.csv", index=False)
    print(f"\nLexicon disagreements on full data: {len(err)} of {len(df)}; by opinion word:")
    print(df.loc[err.index, "Opinion_Word"].value_counts().to_string())


def top_features(pipe):
    """Explainability: the six highest-weighted n-grams per class in the logistic regression."""
    v, m = pipe.named_steps["tfidfvectorizer"], pipe.named_steps["logisticregression"]
    feats = np.array(v.get_feature_names_out())
    coefs = {c: list(feats[np.argsort(m.coef_[i])[::-1][:6]]) for i, c in enumerate(m.classes_)}
    json.dump(coefs, open(MODELS / "lr_top_features.json", "w"), indent=2)
    print("\nTop LR features per class:", json.dumps(coefs))


def plot_confusion(y_te, preds):
    """Chart 9: hold-out confusion matrices for the lexicon and the chosen model."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, name in zip(axes, [LEXICON, BEST_MODEL]):
        cm = confusion_matrix(y_te, preds[name], labels=LABELS)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(title=name, xlabel="Predicted", ylabel="Reference")
    fig.suptitle(f"Sentiment confusion matrices ({TEST_SIZE:.0%} hold-out, n={len(y_te)})", fontweight="bold")
    save_chart(fig, "09_sentiment_confusion_matrices.png")


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_nlp.csv")
    X, y = df.tokens, df.Reference_Sentiment
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    lexicon_rows, lexicon_pred = evaluate_lexicons(df, X_te, y_te)
    majority = metrics_row("Majority-class reference", y_te, pd.Series(y_tr.mode()[0], index=y_te.index))
    trained_rows, fitted = evaluate_trained(X_tr, X_te, y_tr, y_te)
    results = lexicon_rows + [majority] + trained_rows + [masking_test(df, X_tr, X_te, y_tr, y_te)]

    res = pd.DataFrame(results).round(4)
    res.to_csv(TABLES / "sentiment_model_comparison.csv", index=False)
    print(res.to_string(index=False))

    preds = {LEXICON: lexicon_pred, BEST_MODEL: fitted[BEST_MODEL].predict(X_te)}
    save_reports(y_te, preds)
    opinion_word_determinism(df)
    lexicon_errors(df)
    top_features(fitted[BEST_MODEL])
    plot_confusion(y_te, preds)

    # Predicted sentiment for all rows (model trained on the train split only), used downstream
    df["predicted_sentiment"] = fitted[BEST_MODEL].predict(X)
    df["in_test_split"] = df.index.isin(X_te.index)
    df.to_csv(PROCESSED / "customer_voice_nlp.csv", index=False)


# Challenge-set column prefix -> (summary label, model name in classifiers())
CHALLENGE_MODELS = {"nb": ("B. TF-IDF + NB", "B. TF-IDF + Naive Bayes"),
                    "lr": ("C. TF-IDF + LR", BEST_MODEL),
                    "svm": ("D. TF-IDF + SVM", "D. TF-IDF + Linear SVM")}


def challenge_set():
    """Out-of-distribution check: realistic phrasing the templated training data never contains.

    Every model is trained on the full dataset, then scored on the 22 hand-written sentences.
    """
    df = pd.read_csv(PROCESSED / "customer_voice_nlp.csv")
    ch = pd.read_csv(RAW / "sentiment_challenge_set.csv")
    ch["tokens"] = ch.text.map(lambda t: " ".join(preprocess(t)) or "empty")
    models = classifiers()
    for key, (_, name) in CHALLENGE_MODELS.items():
        pipe = make_pipeline(tfidf(), models[name]).fit(df.tokens, df.Reference_Sentiment)
        ch[f"{key}_pred"] = pipe.predict(ch.tokens)
    ch["lexicon_pred"] = ch.tokens.map(lexicon_predict)
    ch["vader_pred"] = ch.text.map(vader_predict)
    ch["vader_tok_pred"] = ch.tokens.map(vader_predict)
    ch["lexicon_neg_pred"] = ch.tokens.map(lexicon_predict_negation)
    ch["lexicon_neg_correct"] = ch.lexicon_neg_pred == ch.expected_sentiment
    ch["lexicon_correct"] = ch.lexicon_pred == ch.expected_sentiment
    for key in [*CHALLENGE_MODELS, "vader", "vader_tok"]:
        ch[f"{key}_correct"] = ch[f"{key}_pred"] == ch.expected_sentiment
    ch.to_csv(TABLES / "sentiment_challenge_results.csv", index=False)

    print(f"\nCHALLENGE SET (n={len(ch)}): lexicon acc={ch.lexicon_correct.mean():.2f}  "
          f"lexicon+negation acc={ch.lexicon_neg_correct.mean():.2f}  NB acc={ch.nb_correct.mean():.2f}  "
          f"LR acc={ch.lr_correct.mean():.2f}  SVM acc={ch.svm_correct.mean():.2f}")
    print(ch[["text", "phenomenon", "expected_sentiment", "lexicon_pred", "lexicon_neg_pred", "nb_pred", "lr_pred",
              "svm_pred"]].to_string(index=False))

    labelled = {"lexicon": "A. Lexicon", "lexicon_neg": "A2. Lexicon + negation",
                "vader": "A3. VADER on raw comments", "vader_tok": "A3b. VADER on cleaned tokens",
                **{key: label for key, (label, _) in CHALLENGE_MODELS.items()}}
    summary = [{"model": f"Challenge set: {label}",
                "accuracy": ch[f"{key}_correct"].mean(),
                "macro_f1": f1_score(ch.expected_sentiment, ch[f"{key}_pred"], average="macro")}
               for key, label in labelled.items()]
    pd.DataFrame(summary).round(4).to_csv(TABLES / "sentiment_challenge_summary.csv", index=False)


if __name__ == "__main__":
    main()
    challenge_set()
