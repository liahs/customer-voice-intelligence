# Findings

Results, evidence files and caveats for each of the project's 12 activities, from problem framing to validation.
All numbers come from `src/run_all.py` (seed 42) on the course dataset. File names refer to `outputs/tables/`
unless a path is given.

---

## Headline story

1. **Resolution time is the dominant driver of negative experience.** Negative rate: ≤6h **1%**, 6–12h **6%**,
   12–24h **48%**, >24h **100%**. Odds ratio for negative sentiment = **11.4 per +1 SD (~6.1h)**, 95% CI 9.9–14.6
   (bootstrap over customers).
2. **Sentiment predicts repeat purchase.** Repeat rate: Positive **72%**, Neutral **51%**, Negative **28%**.
   Positive vs Negative odds ratio = **5.9** (CI 4.6–7.6).
3. **Region, channel, product, issue and source do NOT significantly differ** in sentiment or CSAT
   (all chi-square / Kruskal-Wallis p > 0.18; Cramér's V ≤ 0.06). Visible gaps (e.g. Customer Support 28.7%
   vs Product Availability 21.6% negative) are within random variation.
4. **The text is templated.** Each comment contains one opinion word that maps 1:1 to the label, so trained models
   score 100% in-domain, while the published VADER lexicon scores only 60% (majority class: 57%). On 22 realistic
   comments all models score **45–64%**.
5. **Revenue at risk = ₹37.0 lakh** (24.5% of in-scope revenue). A 12-hour SLA scenario cuts the modelled negative
   rate from **24% to ~8.5%** and revenue at risk by **~₹24 lakh** (associational estimate, not a causal one).

---

## Activity 1 — Problem framing & success metrics
- **Analytical questions:** What drives negative feedback? Which customers/segments are at risk? How does
  sentiment relate to repeat purchase and revenue? What should management do first?
- **Stakeholders:** CX/Customer Support head, Operations/Logistics, Digital product (app), Category managers,
  Marketing/CRM (retention), Finance (revenue at risk), Data/BI team.
- **KPIs (from `data/raw/data_dictionary_and_metrics.xlsx` → Metric Guidance + derived):**
  Negative Sentiment Rate (24.0%), Repeat Purchase Rate (57.5%), Average Resolution Time (11.3h),
  Revenue at Risk (₹37.0 lakh), Topic Share (11–13% per topic), plus Average CSAT (3.46), Low-CSAT rate (25.3%),
  % resolved within 12h (57.1%). Model KPIs: sentiment macro-F1, topic NMI, silhouette.
- **Baseline values:** `kpi_overall.csv`.

## Activity 2 — Data engineering & ingestion
- Pipeline: raw xlsx → staging (lineage columns `_ingested_at`, `_source_file`) → clean → features → warehouse → models → dashboard.
- **9 checkpoint types / 20 checks, all PASS:** schema, row count, PK uniqueness, duplicate rows, nulls,
  domain lists (6 categoricals), ranges (Rating 1–5, CSAT 1–5, flags 0/1, non-negative revenue/time), ID formats, non-empty text.
- Evidence: `ingestion_validation_log.csv`, `src/s02_ingest.py`. Full design in template sheet *Pipeline Design*.
- Caveats: single static file (no incremental load or CDC); no timestamps, so no time-based partitioning.

## Activity 3 — Data quality & features
- Source is clean: 0 nulls, 0 duplicate IDs, 0 duplicate rows, 0 out-of-domain values.
- Rules defined anyway (to make the pipeline robust): label standardisation, whitespace, dedupe, median imputation by
  issue, empty-text removal, **P99 winsorisation of resolution time (26.4h; 24 rows capped, raw kept)**.
- **Quality findings:**
  - Rating ↔ Reference_Sentiment: 0 mismatches (1–2 Neg, 3 Neu, 4–5 Pos). The label is derived from rating, so rating must not be a model feature (leakage).
  - Same Customer_ID has different Region / Revenue / Order_Count across rows (1,843 / 2,009 / 1,942 rows affected),
    so these are treated as feedback-level snapshots.
  - CSAT ≈ Rating (Spearman 0.97), which makes CSAT nearly redundant.
- Features: Is_Negative, Sentiment_Score, Low_CSAT_Flag, Revenue_Per_Order, revenue quartile, resolution band,
  order-frequency band, text length/word count, extracted opinion word.
- Evidence: `transformation_rules.csv`.

## Activity 4 — Warehouse
- Star schema (SQLite `warehouse/cvi_warehouse.db`). **Grain: one row per feedback record.**
- `fact_feedback` + `dim_customer`, `dim_region`, `dim_channel` (+channel_type), `dim_product`, `dim_issue` (+issue_domain),
  `dim_source` (+solicited flag). Surrogate keys, FK indexes, 2 reporting views (`v_kpi_by_issue`, `v_kpi_by_channel_region`).
- Reconciliation 5/5 PASS (rows 2,400, customers 1,114, revenue ₹1,51,24,903.57, negatives 577, 0 orphans).
- Design decision: revenue/orders/region stay on the fact table because they vary within a customer. No SCD is possible without dates.
- Evidence: `warehouse_reconciliation.csv`, template sheet *Warehouse Design*.

## Activity 5 — Exploratory analytics
- Material patterns:
  1. Resolution time vs CSAT ρ = −0.44, vs rating ρ = −0.47 (p < 0.001).
  2. Negative feedback has 18.1h average resolution vs 9.1h for positive.
  3. Repeat purchase differs strongly by sentiment (χ² = 263.6, p < 0.001; −38pp for negative).
  4. No significant differences by region/channel/category/issue/source (see headline 3).
  5. Revenue and order count are unrelated to sentiment (|ρ| < 0.04), so unhappy customers are not lower-value.
- Highest negative rates (directional only): Customer Support 28.7%, Electronics 26.3%, Central 26.2%, Store 25.8%, Social 25.7%.
- Evidence: `kpi_by_*.csv`, `statistical_tests.csv`, `spearman_correlations.csv`, `outcomes_by_sentiment.csv`, charts 01–06.

## Activity 6 — Data mining
- **K-Means** on 8 standardised customer-level features. Silhouette: k=2 0.282 (best but too coarse), k=4 0.194 (chosen).
  | Segment | Customers | Negative | Repeat | Avg resolution | Revenue at risk |
  |---|---|---|---|---|---|
  | At-Risk Detractors | 130 (12%) | 97% | 25% | 18.5h | ₹10.3 lakh |
  | Mixed / Passive | 357 (32%) | 36% | 54% | 12.4h | ₹26.5 lakh |
  | Satisfied Non-Returners | 222 (20%) | 1% | 23% | 8.8h | ₹0.3 lakh |
  | Loyal Promoters | 405 (36%) | 0.1% | 87% | 9.1h | ₹0.02 lakh |
  Satisfied Non-Returners is the non-obvious segment: these customers are happy but don't come back.
- **Apriori** (min support ≥ 50 records): `Resolution >24h ⇒ Negative` (conf 1.00, lift 4.16);
  `Customer Support & 12–24h ⇒ Negative` (conf 0.57, lift 2.36); `Product Availability & 12–24h ⇒ No repeat` (conf 0.63, lift 1.48).
  Slow resolution appears in almost every strong rule.
- Evidence: `kmeans_model_selection.csv`, `customer_segments_profile.csv`, `association_rules.csv`, charts 07–08.
- Caveats: low silhouette (overlapping clusters); k is a business choice; clusters depend on scaling; rules are associations, not causes.

## Activity 7 — NLP preprocessing
- Steps and their effect on vocabulary (53 → 27 terms; 20.8 → 2.0 tokens/doc): lower-case → strip punctuation →
  **join multi-word issue phrases** (otherwise "app experience" disappears) → tokenise → English stop words
  (negations kept) → domain/template stop words → light lemmatisation → remove channel/category words (prevents leakage of structured fields).
- Evidence: `nlp_preprocessing_log.csv` (before/after example per step), `nlp_final_vocabulary.csv`, tests TC11–TC12.

## Activity 8 — Sentiment analysis
- 80/20 stratified hold-out (n_test = 480) + 5-fold CV. Rating excluded as a feature.
  | Model | Accuracy | Macro-F1 |
  |---|---|---|
  | Majority-class reference | 0.571 | 0.242 |
  | Hand-written lexicon / + negation | 1.000 | 1.000 |
  | VADER (published lexicon), raw comments | 0.604 | 0.470 |
  | VADER, cleaned tokens | 0.694 | 0.656 |
  | TF-IDF + NB / LR / Linear SVM | 1.000 | 1.000 (CV 1.000 ± 0.000) |
  | LR with opinion word masked | 0.571 | 0.242 |
- Why 100%: each of the 19 opinion words maps to exactly one label (`opinion_word_label_determinism.csv`).
  The masking test proves the model relies only on that word. The hand-written lexicon contains every polar
  template word, so its 1.000 is by construction. The published VADER lexicon barely beats the majority class on
  raw text: filler words ("affected", "beauty") carry polarity, five opinion words (fast, smooth, slow, late,
  unhelpful) are unknown to it, and it rates "okay"/"acceptable" as positive.
- **Out-of-distribution challenge set (22 realistic sentences):** lexicon 45%, lexicon + negation 64%,
  VADER 55% (all explicit negations right; sarcasm and Hinglish wrong), TF-IDF NB / LR / SVM 50% each. NB and LR default to Positive on unseen words; the SVM defaults to
  Negative (8 of the 11 unseen-word sentences), so the same 50% comes from different errors.
  Failures: sarcasm, implicit complaints ("parcel turned up two days late"), Hinglish, mixed opinions.
- Evidence: `sentiment_model_comparison.csv`, `sentiment_challenge_results.csv`, chart 09, `outputs/models/lr_top_features.json`.

## Activity 9 — Topic / theme intelligence
- Experiment 1 (with channel/category words): NMF NMI vs issue 0.03, so topics grouped by channel/product rather than theme.
- Experiment 2 (theme words only): **NMF NMI = 1.00, LDA NMI = 0.91**. All 8 issue themes recovered.
- Topic shares 11.3–13.5% (Pricing largest). Negative rate by topic 21.6–28.7%; Customer Support has the largest
  share of revenue at risk (₹5.5 lakh, 14.9% of negatives), but differences aren't significant.
- Evidence: `topic_model_comparison.csv`, `topic_top_terms_*.csv`, `topic_business_relevance.csv`, `topic_share_by_*.csv`, charts 10–11.

## Activity 10 — Integrated intelligence
- Repeat-purchase model (CV ROC-AUC 0.68): only predicted sentiment is significant. Resolution time's effect on repeat
  purchase appears to run through sentiment (it isn't significant once sentiment is included).
- Negative-sentiment model (CV ROC-AUC 0.90): resolution time is the only clear driver (OR 11.4,
  CI 9.9–14.6). Home category's CI just excludes 1 (1.00–2.14): expected by chance among 25 coefficients, and the
  χ² test for product category is null (p = 0.79). CIs use 300 bootstrap resamples of customers, not records.
- **Hotspot testing:** 152 segment×topic cells, binomial test vs 24% baseline, Benjamini-Hochberg FDR.
  The top cell, Marketplace × Customer Support (40% negative, n=72, p=0.002), has **q = 0.25, so it is not significant**.
  0 cells survive FDR at 10%.
- Revenue at risk by customer segment × topic: `revenue_at_risk_segment_x_topic.csv`.
- Scenario (resolution capped at 12h, 43% of records affected): ~374 fewer negatives, repeat 57.5% → 61.7%,
  revenue at risk −₹24.0 lakh.
- Evidence: `*_odds_ratios.csv`, `hotspots_segment_topic_fdr.csv`, `customer_segment_outcomes.csv`, `scenario_resolution_cap_12h.csv`, charts 12–13.

## Activity 11 — Decision layer
- `outputs/dashboard.html` (KPI tiles, prioritised actions, evidence charts), `management_kpi_view.csv` (11 KPIs).
- Prioritised actions (score = impact × confidence ÷ effort): see `prioritised_recommendations.csv`.
  1. >24h zero-tolerance escalation queue · 2. At-Risk Detractor recovery outreach · 3. 12h resolution SLA ·
  4. Re-engage Satisfied Non-Returners · 5. Daily sentiment + resolution alerting · 6. Monitor Marketplace × Support ·
  7. Upgrade the NLP pipeline before using it on real free-text feedback.
- The template sheet *Business KPI Dashboard* is filled with these.

## Activity 12 — Validation
- 24 automated test cases across ingestion, cleaning, warehouse, NLP, sentiment, topics, mining, KPIs and the decision layer: **24/24 PASS**
  (`test_results.csv`, template sheet *Test Cases*). The full pipeline reruns in ~20s with a fixed seed.

---

## Limitations (use across the "assumptions, risks, limitations" questions)
- Anonymised and largely synthetic data: templated text, evenly balanced categories, labels derived from rating.
- No timestamps: no trends, seasonality, before/after evaluation or time-based train/test split.
- Customer attributes are inconsistent across a customer's rows, so customer-level revenue is approximate.
- All findings are associational. Resolution time may be a proxy (complex cases take longer *and* annoy customers).
- In-domain NLP performance (100%) does not transfer to real text (45–64%). Use a transformer model fine-tuned
  on labelled real feedback, plus multilingual/Hinglish handling, before production.
- Multiple comparisons: segment-level gaps must be FDR-tested before acting on them.
- Revenue at Risk counts the full revenue of customers giving negative feedback. It's an upper bound, not expected loss.
- Repeat_Purchase_Flag timing relative to feedback is unknown, so the direction of causality is uncertain.
