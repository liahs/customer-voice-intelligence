# Customer Voice Intelligence

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Tests: 24/24](https://img.shields.io/badge/tests-24%2F24%20passing-brightgreen)
![Runtime ~35 s](https://img.shields.io/badge/full%20run-~35%20s-lightgrey)

An end-to-end pipeline that turns 2,400 customer feedback records into decisions: validated ingestion,
a star-schema warehouse, segmentation, sentiment and topic models, statistical driver analysis and a
management dashboard. Built for the MSDS major project *MSDS-MAJOR-CVI-001* (anonymised client
*InsightRetail India*), with a robustness audit of the text models on top.

## Key findings

| Finding | Evidence |
|---|---|
| **Resolution time is the strongest predictor of negative feedback.** Negative rate rises from 1% (≤ 6 h) to 48% (12–24 h) and 100% (> 24 h); odds ratio 11.4 per SD (95% CI 9.9–14.6). | [odds ratios](outputs/tables/negative_sentiment_drivers_odds_ratios.csv) |
| **Segment "hotspots" are noise.** None of 152 segment × topic cells is significant after false-discovery-rate control (best q = 0.25). | [hotspot tests](outputs/tables/hotspots_segment_topic_fdr.csv) |
| **Perfect sentiment scores mislead.** Every trained model reaches macro-F1 1.00 on held-out data, because one template word decides the label; the published VADER lexicon reaches only 0.47. On 22 hand-written realistic comments accuracy drops to 45–64%. | [challenge set](outputs/tables/sentiment_challenge_summary.csv) |
| **Topics follow corpus construction.** The same data gives NMI 0.03 or 1.00 against issue labels depending only on whether channel and category words are kept. | [topic comparison](outputs/tables/topic_model_comparison.csv) |

<p align="center">
  <img src="outputs/charts/12_resolution_band_outcomes.png" alt="Negative rate and repeat-purchase rate by resolution-time band" width="640">
</p>

All findings are associational, and the course dataset is partly synthetic. Full results, caveats and
numbers per activity are in [FINDINGS.md](FINDINGS.md).

## Pipeline

```mermaid
flowchart LR
    A[Excel source] --> B[Ingest + 20<br/>validation checks]
    B --> C[Clean +<br/>features]
    C --> D[(SQLite<br/>star schema)]
    C --> E[EDA +<br/>statistics]
    C --> F[Mining:<br/>K-Means, Apriori]
    C --> G[NLP:<br/>sentiment, topics]
    E --> H[Integrated drivers<br/>+ FDR hotspots]
    F --> H
    G --> H
    D --> I[Decision layer:<br/>KPIs, dashboard]
    H --> I
    I --> J[24 automated<br/>tests]
```

## Run it

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
cd src && ../.venv/bin/python run_all.py      # ~35 s, seed 42, ends with 24/24 tests
```

The course dataset is not public, so the pipeline picks its data automatically:

| Mode | When | Input | Results |
|---|---|---|---|
| **sample** | no course dataset (anyone cloning this repo) | random stand-in data from [`make_sample_data.py`](src/make_sample_data.py) | `outputs/sample/` |
| **real** | `data/raw/client_customer_voice.xlsx` is present | the course dataset | `outputs/` |

Force a mode with `CVI_DATA=sample` or `CVI_DATA=real`. The sample data has the same 15 columns, value
domains and comment pattern, so every stage and test runs, but its numbers will not match the findings
above, and the recommendation text is written for the real results.

## Scripts

| # | Stage | Script | Main evidence |
|---|---|---|---|
| 1 | Problem framing | see [FINDINGS.md](FINDINGS.md) | KPI definitions |
| 2 | Ingestion | [`s02_ingest.py`](src/s02_ingest.py) | `ingestion_validation_log.csv` |
| 3 | Data quality & features | [`s03_clean_features.py`](src/s03_clean_features.py) | `transformation_rules.csv` |
| 4 | Warehouse | [`s04_warehouse.py`](src/s04_warehouse.py) | `warehouse_reconciliation.csv` |
| 5 | Exploratory analysis | [`s05_eda.py`](src/s05_eda.py) | `kpi_by_*.csv`, `statistical_tests.csv`, charts 01–06 |
| 6 | Data mining | [`s06_mining.py`](src/s06_mining.py) | `customer_segments_profile.csv`, `association_rules.csv`, charts 07–08 |
| 7 | NLP preprocessing | [`s07_nlp_preprocess.py`](src/s07_nlp_preprocess.py) | `nlp_preprocessing_log.csv` |
| 8 | Sentiment | [`s08_sentiment.py`](src/s08_sentiment.py) | `sentiment_model_comparison.csv`, `sentiment_challenge_results.csv`, chart 09 |
| 9 | Topics | [`s09_topics.py`](src/s09_topics.py) | `topic_model_comparison.csv`, `topic_business_relevance.csv`, charts 10–11 |
| 10 | Integrated intelligence | [`s10_integrated.py`](src/s10_integrated.py) | odds-ratio tables, `hotspots_segment_topic_fdr.csv`, charts 12–13 |
| 11 | Decision layer | [`s11_decision_layer.py`](src/s11_decision_layer.py) | `management_kpi_view.csv`, `prioritised_recommendations.csv`, `dashboard.html` |
| 12 | Validation | [`s12_validation.py`](src/s12_validation.py) | `test_results.csv` (24 test cases) |

Evidence files are in [`outputs/tables/`](outputs/tables) and [`outputs/charts/`](outputs/charts).
The [dashboard](outputs/dashboard.html) is a single HTML file: download it and open it in a browser.

## Repository layout

```
src/                  pipeline scripts (s02–s12), run_all.py, make_sample_data.py, config.py, plotting.py
data/raw/             sentiment_challenge_set.csv (original); course files go here locally, never committed
outputs/tables/       aggregate result tables from the real data
outputs/charts/       13 charts
outputs/dashboard.html
FINDINGS.md           results, evidence and caveats per activity
```

Generated when you run the pipeline (not committed): `data/staging/`, `data/processed/`, `warehouse/*.db`,
and for sample runs `data/sample/` and `outputs/sample/`.

## Data and license

The client dataset, data dictionary, analysis template and workbook are course materials and are **not included**.
`outputs/` holds aggregate results only; record-level outputs stay local. To run on the course data, place
`client_customer_voice.xlsx` and (optionally) `analysis_template.xlsx` in `data/raw/`; without the template a blank
one with the same sheets is created.

Code is released under the [MIT License](LICENSE). Course materials are not covered.
