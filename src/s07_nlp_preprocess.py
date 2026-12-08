"""Activity 7 - Reproducible NLP pre-processing.

Steps (each logged with a before/after example and vocabulary size):
  1. Lower-casing             - 'Good' and 'good' are the same token
  2. Punctuation/digit strip  - remove non-letters that carry no sentiment here
  2b. Phrase joining        - multi-word issue phrases -> single tokens ('app experience' -> app_experience)
  3. Tokenisation             - whitespace/regex word tokens
  4. Stop-word removal        - generic English stop words (negations kept)
  5. Domain stop-word removal - template boilerplate ('experience', 'channel', 'order', ...)
  6. Light lemmatisation      - rule-based plural/verb suffix normalisation (no external downloads)
Outputs: data/processed/customer_voice_nlp.csv with clean_text + tokens.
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


def lower(t): return t.lower()
PHRASES = {"app experience": "app_experience", "delivery delay": "delivery_delay", "refund delay": "refund_delay",
           "customer support": "customer_support", "product quality": "product_quality",
           "product availability": "product_availability"}


def strip_punct(t): return re.sub(r"[^a-z\s]", " ", t)
def join_phrases(t):
    for k, v in PHRASES.items():
        t = t.replace(k, v)
    return t
def tokenize(t): return re.findall(r"[a-z_]+", t)
def rm_stop(toks): return [w for w in toks if w not in STOP]
def rm_domain(toks): return [w for w in toks if w not in DOMAIN_STOP]
def lemmatize(toks): return [LEMMA.get(w, w) for w in toks]


def preprocess(text, drop_entities=True):
    toks = lemmatize(rm_domain(rm_stop(tokenize(join_phrases(strip_punct(lower(text)))))))
    if drop_entities:
        toks = [w for w in toks if w not in ENTITY_WORDS]
    return toks


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_clean.csv")
    texts = df.Feedback_Text

    stages, ex = [], texts.iloc[1]
    s = texts.map(lower); stages.append(("1 Lower-case", s, s.iloc[1]))
    s = s.map(strip_punct); stages.append(("2 Strip punctuation/digits", s, s.iloc[1]))
    s = s.map(join_phrases); stages.append(("2b Join multi-word issue phrases", s, s.iloc[1]))
    t = s.map(tokenize); stages.append(("3 Tokenise", t, t.iloc[1]))
    t = t.map(rm_stop); stages.append(("4 Remove English stop words (keep negations)", t, t.iloc[1]))
    t = t.map(rm_domain); stages.append(("5 Remove domain/template stop words", t, t.iloc[1]))
    t = t.map(lemmatize); stages.append(("6 Light lemmatisation", t, t.iloc[1]))
    t = t.map(lambda x: [w for w in x if w not in ENTITY_WORDS]); stages.append(("7 Remove channel/category entity words", t, t.iloc[1]))

    log = []
    for name, ser, example in stages:
        tok = ser if isinstance(ser.iloc[0], list) else ser.str.split()
        vocab = set(w for x in tok for w in x)
        log.append({"step": name, "vocab_size": len(vocab), "avg_tokens_per_doc": round(tok.str.len().mean(), 2),
                    "example": example if isinstance(example, str) else " ".join(example)})
    log = pd.DataFrame(log)
    log.loc[-1] = {"step": "0 Raw text", "vocab_size": len(set(texts.str.split().sum())),
                   "avg_tokens_per_doc": round(texts.str.split().str.len().mean(), 2), "example": ex}
    log = log.sort_index().reset_index(drop=True)
    log.to_csv(TABLES / "nlp_preprocessing_log.csv", index=False)

    df["tokens"] = t.map(" ".join)
    df["tokens_with_entities"] = texts.map(lambda x: " ".join(preprocess(x, drop_entities=False)))
    df.to_csv(PROCESSED / "customer_voice_nlp.csv", index=False)

    vocab = pd.Series([w for x in t for w in x]).value_counts()
    vocab.rename_axis("token").reset_index(name="freq").to_csv(TABLES / "nlp_final_vocabulary.csv", index=False)
    pd.set_option("display.max_colwidth", 90)
    print(log.to_string(index=False))
    print(f"\nFinal vocabulary ({len(vocab)} tokens):\n", vocab.to_string())


if __name__ == "__main__":
    main()
