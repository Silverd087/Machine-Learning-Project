"""Clean another NetFlow-v3 CSV (e.g. NF-UNSW-NB15-v3 for E3) with the training dataset's settings.

Same steps as cleaning.py, except the constant-feature list comes from the training cleaning report, so the
output has exactly the training feature columns (a column constant in the training data is dropped here too,
and a column constant only here is kept).

Usage:
    python src/clean_like_training.py dataset/unsw/NF-UNSW-NB15-v3.csv data/processed/NF-UNSW-NB15-v3_clean.parquet \
        reports/cleaning_report_unsw.json [--training-report reports/cleaning_report.json]
"""
import argparse
import json
import time

import pyarrow as pa
import pyarrow.parquet as pq

from cleaning import clean_netflow, describe, read_csv_downcast


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("raw_csv")
    ap.add_argument("out_parquet")
    ap.add_argument("report_json")
    ap.add_argument("--training-report", default="reports/cleaning_report.json")
    a = ap.parse_args()
    t0 = time.time()
    constant = json.load(open(a.training_report))["constant_features_dropped"]
    df = read_csv_downcast(a.raw_csv)
    df, rep = clean_netflow(df, constant_cols=constant)
    rep["summary"] = describe(df)
    rep["constant_features_from"] = a.training_report
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), a.out_parquet, compression="zstd",
                   row_group_size=1_000_000)
    rep["output"] = a.out_parquet
    with open(a.report_json, "w") as f:
        json.dump(rep, f, indent=1)
    print(f"{rep['rows_in']:,} -> {rep['rows_out']:,} rows in {time.time() - t0:.0f}s; "
          f"unmapped attack names: {rep['unmapped_attack_names']}")


if __name__ == "__main__":
    main()
