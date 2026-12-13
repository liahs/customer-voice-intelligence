"""Run the full Customer Voice Intelligence pipeline end-to-end (reproducible, seed 42)."""
import runpy
import time
import warnings

warnings.filterwarnings("ignore")

STAGES = ["s02_ingest", "s03_clean_features", "s04_warehouse", "s05_eda", "s06_mining", "s07_nlp_preprocess",
          "s08_sentiment", "s09_topics", "s10_integrated", "s12_validation", "s11_decision_layer"]

if __name__ == "__main__":
    from config import DATA_MODE, OUT, RAW_FILE

    if DATA_MODE == "sample" and not RAW_FILE.exists():
        runpy.run_module("make_sample_data", run_name="__main__")
    print(f"DATA MODE: {DATA_MODE}  (input: {RAW_FILE.relative_to(RAW_FILE.parents[2])}, results: {OUT.relative_to(OUT.parents[1] if DATA_MODE == "sample" else OUT.parent)}/)")
    t0 = time.time()
    for s in STAGES:
        print(f"\n{'=' * 20} {s} {'=' * 20}")
        runpy.run_module(s, run_name="__main__")
    print(f"\nPipeline complete in {time.time() - t0:.0f}s")
