# Customer Voice Intelligence — MSDS Major Project (MSDS-MAJOR-CVI-001)

End-to-end pipeline for the anonymised client *InsightRetail India*: ingestion → data quality →
star-schema warehouse → exploratory analytics → data mining → NLP (sentiment + topics) →
integrated customer intelligence → management decision layer → automated validation.

## Folder layout

```
data/raw/          source files (client dataset, data dictionary, analysis template, sentiment challenge set)
data/staging/      ingested copy with lineage columns
data/processed/    cleaned, NLP and integrated analytical tables
warehouse/         cvi_warehouse.db  (SQLite star schema + reporting views)
src/               one script per workbook activity (s02 … s12) + run_all.py
outputs/tables/    every result table (CSV) - the evidence base
outputs/charts/    13 charts (PNG)
outputs/dashboard.html                 management KPI dashboard (open in a browser)
outputs/Completed_Analysis_Template.xlsx  the supplied template, all 6 sheets filled
outputs/run_log.txt                    full console log of the last run
docs/Project_Workbook.docx             the workbook to complete and submit
FINDINGS.md                            activity-by-activity results reference
```

## Reproduce

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
cd src && ../.venv/bin/python run_all.py      # ~20 s, seed 42, ends with 24/24 tests
```

## Scripts → workbook activities

| Activity | Script | Main evidence |
|---|---|---|
| 1 Problem framing | — (see FINDINGS.md) | KPI definitions from data dictionary |
| 2 Ingestion | `s02_ingest.py` | `ingestion_validation_log.csv` |
| 3 Data quality & features | `s03_clean_features.py` | `transformation_rules.csv` |
| 4 Warehouse | `s04_warehouse.py` | `cvi_warehouse.db`, `warehouse_reconciliation.csv` |
| 5 EDA | `s05_eda.py` | `kpi_by_*.csv`, `statistical_tests.csv`, charts 01–06 |
| 6 Data mining | `s06_mining.py` | `customer_segments_profile.csv`, `association_rules.csv`, charts 07–08 |
| 7 NLP preprocessing | `s07_nlp_preprocess.py` | `nlp_preprocessing_log.csv` |
| 8 Sentiment | `s08_sentiment.py` | `sentiment_model_comparison.csv`, `sentiment_challenge_results.csv`, chart 09 |
| 9 Topics | `s09_topics.py` | `topic_model_comparison.csv`, `topic_business_relevance.csv`, charts 10–11 |
| 10 Integrated intelligence | `s10_integrated.py` | odds-ratio tables, `hotspots_segment_topic_fdr.csv`, scenario, charts 12–13 |
| 11 Decision layer | `s11_decision_layer.py` | `management_kpi_view.csv`, `prioritised_recommendations.csv`, `dashboard.html` |
| 12 Validation | `s12_validation.py` | `test_results.csv` (24 test cases) |

## Data

The client dataset, data dictionary, analysis template and workbook are course materials and are **not included**
in this repository. To reproduce, place them in `data/raw/` as:
`client_customer_voice.xlsx`, `data_dictionary_and_metrics.xlsx`, `analysis_template.xlsx`
The workbook-filling script (`docs/build_workbook_draft.py`) is kept local.
`data/raw/sentiment_challenge_set.csv` is original and included.

## License

Code is released under the [MIT License](LICENSE). Course materials (dataset, template, workbook) are not covered and are not included.
