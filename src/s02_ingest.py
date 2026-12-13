"""Activity 2 - Ingestion & staging with validation checkpoints.

Source (raw xlsx) -> schema/domain/range validation -> staging CSV + validation log.
"""
import json
import re

import pandas as pd

from config import RAW_FILE, RAW_SHEET, SCHEMA, STAGING, TABLES, ensure_dirs


def validate(df: pd.DataFrame) -> list[dict]:
    """Run the validation checkpoints. Each returns a dict with check, status, detail."""
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    missing_cols = set(SCHEMA) - set(df.columns)
    extra_cols = set(df.columns) - set(SCHEMA)
    add("CP1 schema: expected columns present", not missing_cols,
        f"missing={sorted(missing_cols)} extra={sorted(extra_cols)}")
    add("CP2 row count > 0", len(df) > 0, f"rows={len(df)}")
    add("CP3 primary key Feedback_ID unique", df["Feedback_ID"].is_unique,
        f"duplicates={df['Feedback_ID'].duplicated().sum()}")
    add("CP4 no fully duplicated rows", not df.duplicated().any(), f"duplicates={df.duplicated().sum()}")
    nulls = df.isna().sum()
    add("CP5 no nulls in any column", nulls.sum() == 0, json.dumps(nulls[nulls > 0].to_dict()))

    for col, (_kind, rule) in SCHEMA.items():
        if col not in df.columns or rule is None:
            continue
        s = df[col]
        if isinstance(rule, set):
            bad = ~s.isin(rule)
            add(f"CP6 domain {col}", bad.sum() == 0, f"invalid={bad.sum()} values={sorted(s[bad].unique())[:5]}")
        elif isinstance(rule, tuple):
            lo, hi = rule
            bad = pd.Series(False, index=s.index)
            if lo is not None:
                bad |= s < lo
            if hi is not None:
                bad |= s > hi
            add(f"CP7 range {col} in [{lo}, {hi}]", bad.sum() == 0, f"out_of_range={bad.sum()}")
        elif isinstance(rule, str):
            bad = ~s.astype(str).str.match(re.compile(rule))
            add(f"CP8 format {col} ~ {rule}", bad.sum() == 0, f"invalid={bad.sum()}")

    empty_text = df["Feedback_Text"].astype(str).str.strip().eq("")
    add("CP9 Feedback_Text non-empty", empty_text.sum() == 0, f"empty={empty_text.sum()}")
    return checks


def main():
    ensure_dirs()
    df = pd.read_excel(RAW_FILE, sheet_name=RAW_SHEET)
    df["_ingested_at"] = pd.Timestamp.now().isoformat(timespec="seconds")
    df["_source_file"] = RAW_FILE.name

    checks = validate(df.drop(columns=["_ingested_at", "_source_file"]))
    log = pd.DataFrame(checks)
    log.to_csv(TABLES / "ingestion_validation_log.csv", index=False)
    df.to_csv(STAGING / "stg_customer_voice.csv", index=False)

    print(f"Ingested {len(df)} rows x {df.shape[1] - 2} source columns")
    print(log.to_string(index=False))
    if (log.status == "FAIL").any():
        raise SystemExit("Validation failed - see ingestion_validation_log.csv")


if __name__ == "__main__":
    main()
