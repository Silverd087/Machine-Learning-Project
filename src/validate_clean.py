"""Independent checks on the cleaned Parquet file. Exits non-zero if any check fails.

Usage: python src/validate_clean.py <clean.parquet> <cleaning_report.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from cleaning import META_COLS

path, report_path = sys.argv[1], sys.argv[2]
df = pd.read_parquet(path)
rep = json.load(open(report_path))
feats = [c for c in df.columns if c not in META_COLS + ["Family"]]
num = df[feats].select_dtypes("number")

checks = {
    "row count matches report": len(df) == rep["rows_out"],
    "rows_in - dropped == rows_out": rep["rows_in"] - rep["rows_with_missing_dropped"]
        - rep["exact_duplicates_dropped"] == rep["rows_out"],
    "no missing values": not df.isna().any().any(),
    "no infinite values": not np.isinf(num.to_numpy(dtype="float64")).any(),
    "no exact duplicates": not pd.util.hash_pandas_object(df.drop(columns="Family"), index=False).duplicated().any(),
    "no constant features": all(df[c].nunique() > 1 for c in feats),
    "sorted by start time": df["FLOW_START_MILLISECONDS"].is_monotonic_increasing,
    "Label consistent with Attack": ((df["Attack"].astype(str) != "Benign") == (df["Label"] == 1)).all(),
    "every Attack mapped to a Family": not (df["Family"] == "unknown").any(),
    "Benign <=> Family benign": ((df["Attack"].astype(str) == "Benign") == (df["Family"] == "benign")).all(),
}
for k, ok in checks.items():
    print(f"[{'PASS' if ok else 'FAIL'}] {k}")
print(f"{len(df):,} rows, {len(feats)} feature columns, {df.memory_usage(deep=True).sum()/1e9:.1f} GB in memory")
sys.exit(0 if all(checks.values()) else 1)
