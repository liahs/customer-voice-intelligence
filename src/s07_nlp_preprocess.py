"""Activity 7 - Reproducible NLP pre-processing.

Steps (each logged with a before/after example and vocabulary size):
  1. Lower-casing             - 'Good' and 'good' are the same token
  2. Punctuation/digit strip  - remove non-letters that carry no sentiment here
  2b. Phrase joining        - multi-word issue phrases -> single tokens ('app experience' -> app_experience)
  3. Tokenisation             - whitespace/regex word tokens
  4. Stop-word removal        - generic English stop words (negations kept)
  5. Domain stop-word removal - template boilerplate ('experience', 'channel', 'order', ...)
  6. Light lemmatisation      - rule-based plural/verb suffix normalisation (no external downloads)
  7. Entity-word removal      - channel/category words, so structured fields do not leak into text models
Outputs: data/processed/customer_voice_nlp.csv with tokens (and tokens_with_entities, the result before
step 7, for the topic-model experiment).
"""
import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from config import PROCESSED, TABLES, ensure_dirs

NEGATIONS = {"no", "not", "nor", "never", "none", "cannot"}
STOP = set(ENGLISH_STOP_WORDS) - NEGATIONS
# Words repeated in every templated feedback: they add no information for sentiment/topic
DOMAIN_STOP = {"experience", "used", "channel", "order", "affected", "overall", "use"}
# Channel / category words: useful for joins, but they would leak structured fields into text models
ENTITY_WORDS = {"app", "web", "marketplace", "store", "home", "grocery", "beauty", "fashion", "electronics"}
LEMMA = {"delays": "delay", "refunds": "refund", "products": "product", "disappointed": "disappoint",
         "satisfied": "satisfy", "pricing": "price", "prices": "price", "packages": "package", "packaging": "package"}


PHRASES = {"app experience": "app_experience", "delivery delay": "delivery_delay", "refund delay": "refund_delay",
           "customer support": "customer_support", "product quality": "product_quality",
           "product availability": "product_availability"}
TOKEN_PATTERN = r"[a-z_]+"   # a token: lower-case letters, with underscores joining phrases
EXAMPLE_ROW = 1              # the comment shown as the before/after example in the log


def lower(t):
    return t.lower()


def strip_punct(t):
    return re.sub(r"[^a-z\s]", " ", t)


def join_phrases(t):
    for phrase, token in PHRASES.items():
        t = t.replace(phrase, token)
    return t


def tokenize(t):
    return re.findall(TOKEN_PATTERN, t)


def rm_stop(toks):
    return [w for w in toks if w not in STOP]


def rm_domain(toks):
    return [w for w in toks if w not in DOMAIN_STOP]


def lemmatize(toks):
    return [LEMMA.get(w, w) for w in toks]


def rm_entities(toks):
    return [w for w in toks if w not in ENTITY_WORDS]


# The pipeline, in order: (log label, function). Steps 1-2b work on text, the rest on token lists.
STEPS = [
    ("1 Lower-case", lower),
    ("2 Strip punctuation/digits", strip_punct),
    ("2b Join multi-word issue phrases", join_phrases),
    ("3 Tokenise", tokenize),
    ("4 Remove English stop words (keep negations)", rm_stop),
    ("5 Remove domain/template stop words", rm_domain),
    ("6 Light lemmatisation", lemmatize),
    ("7 Remove channel/category entity words", rm_entities),
]


def preprocess(text):
    """Run every step on one comment and return its tokens."""
    for _, step in STEPS:
        text = step(text)
    return text


def opinion_lemmas(opinion_words):
    """Opinion words as they appear after pre-processing (e.g. 'disappointed' -> 'disappoint')."""
    return set(lemmatize(list(opinion_words)))


def preprocessing_log(texts, stages):
    """Vocabulary size, average length and an example after each step, starting from the raw text."""
    log = []
    for name, ser in stages:
        example = ser.iloc[EXAMPLE_ROW]
        tok = ser if isinstance(ser.iloc[0], list) else ser.str.split()
        vocab = set(w for x in tok for w in x)
        log.append({"step": name, "vocab_size": len(vocab), "avg_tokens_per_doc": round(tok.str.len().mean(), 2),
                    "example": example if isinstance(example, str) else " ".join(example)})
    log = pd.DataFrame(log)
    log.loc[-1] = {"step": "0 Raw text", "vocab_size": len(set(texts.str.split().sum())),
                   "avg_tokens_per_doc": round(texts.str.split().str.len().mean(), 2),
                   "example": texts.iloc[EXAMPLE_ROW]}
    return log.sort_index().reset_index(drop=True)


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_clean.csv")
    texts = df.Feedback_Text

    # apply the steps one at a time, keeping each intermediate result for the log
    stages, t = [], texts
    for name, step in STEPS:
        t = t.map(step)
        stages.append((name, t))
    log = preprocessing_log(texts, stages)
    log.to_csv(TABLES / "nlp_preprocessing_log.csv", index=False)

    df["tokens"] = t.map(" ".join)
    df["tokens_with_entities"] = stages[-2][1].map(" ".join)   # result of step 6, before entity removal
    df.to_csv(PROCESSED / "customer_voice_nlp.csv", index=False)

    vocab = pd.Series([w for x in t for w in x]).value_counts()
    vocab.rename_axis("token").reset_index(name="freq").to_csv(TABLES / "nlp_final_vocabulary.csv", index=False)
    pd.set_option("display.max_colwidth", 90)
    print(log.to_string(index=False))
    print(f"\nFinal vocabulary ({len(vocab)} tokens):\n", vocab.to_string())


if __name__ == "__main__":
    main()
