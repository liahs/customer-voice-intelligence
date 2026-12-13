"""Generate a synthetic stand-in for the course dataset, so the pipeline runs without it.

Every value is drawn at random (seed 42); nothing is copied from the course data. The file has the same
15 columns, value domains and comment pattern the pipeline expects, so all stages and tests run, but its
numbers do not reproduce the reported results (those come from the real data, kept in outputs/).

Usage:  python make_sample_data.py   (run_all.py calls it automatically when no real data is present)
"""
import numpy as np
import pandas as pd

from config import RANDOM_STATE, RAW_SHEET, SAMPLE_FILE, SCHEMA

N_RECORDS = 2400
N_CUSTOMERS = 1100

# Opinion words by sentiment band (rating 1-2 Negative, 3 Neutral, 4-5 Positive)
WORDS = {
    "Negative": ["poor", "slow", "late", "broken", "confusing", "unhelpful", "disappointed"],
    "Neutral": ["okay", "average", "acceptable", "standard", "normal"],
    "Positive": ["good", "excellent", "fast", "smooth", "helpful", "easy", "satisfied"],
}


def make(n=N_RECORDS, seed=RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pick = lambda col: rng.choice(sorted(SCHEMA[col][1]), n)

    region, channel, category = pick("Region"), pick("Channel"), pick("Product_Category")
    issue, source = pick("Issue_Category"), pick("Feedback_Source")

    # Slower resolution -> lower rating (a smooth trend plus noise, not a hard rule)
    resolution = np.clip(rng.gamma(3.0, 3.7, n), 0.5, 48).round(1)
    rating = np.clip(np.rint(4.6 - 0.13 * resolution + rng.normal(0, 0.9, n)), 1, 5).astype(int)
    sentiment = np.where(rating <= 2, "Negative", np.where(rating == 3, "Neutral", "Positive"))
    word = [rng.choice(WORDS[s]) for s in sentiment]

    text = [f"The {i.lower()} experience was {w}. I used the {c.lower()} channel for my {p.lower()} order "
            f"and this affected my overall experience." for i, w, c, p in zip(issue, word, channel, category)]

    csat = np.clip(rating + rng.normal(0, 0.35, n), 1, 5).round(1)
    repeat = (rng.random(n) < 0.2 + 0.12 * (rating - 1)).astype(int)

    return pd.DataFrame({
        "Feedback_ID": [f"FB-{i:05d}" for i in range(1, n + 1)],
        "Customer_ID": [f"C-{c:05d}" for c in rng.integers(1, N_CUSTOMERS + 1, n)],
        "Region": region,
        "Channel": channel,
        "Product_Category": category,
        "Issue_Category": issue,
        "Rating": rating,
        "Feedback_Text": text,
        "Reference_Sentiment": sentiment,
        "Customer_Revenue_INR": rng.lognormal(8.6, 0.6, n).round(2),
        "Order_Count": 1 + rng.poisson(4, n),
        "Repeat_Purchase_Flag": repeat,
        "Resolution_Time_Hours": resolution,
        "CSAT_Score": csat,
        "Feedback_Source": source,
    })


def main():
    SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    df = make()
    df.to_excel(SAMPLE_FILE, sheet_name=RAW_SHEET, index=False)
    print(f"Wrote synthetic sample: {SAMPLE_FILE} ({len(df)} rows, {df.Customer_ID.nunique()} customers)")


if __name__ == "__main__":
    main()
