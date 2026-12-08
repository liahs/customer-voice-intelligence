"""Run the full Customer Voice Intelligence pipeline end-to-end (reproducible, seed 42)."""
import runpy
import time
import warnings

warnings.filterwarnings("ignore")

STAGES = ["s02_ingest", "s03_clean_features", "s04_warehouse", "s05_eda", "s06_mining", "s07_nlp_preprocess",
          "s08_sentiment", "s09_topics", "s10_integrated", "s12_validation", "s11_decision_layer"]

if __name__ == "__main__":
    t0 = time.time()
    for s in STAGES:
        print(f"\n{'=' * 20} {s} {'=' * 20}")
        runpy.run_module(s, run_name="__main__")
    print(f"\nPipeline complete in {time.time() - t0:.0f}s")
