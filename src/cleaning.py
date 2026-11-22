"""Deliverable 1 - data cleaning for NetFlow-v3 datasets (NF-CSE-CIC-IDS2018-v3, NF-UNSW-NB15-v3).

Steps (proposal section 4, "Cleaning"):
  1. normalise column names, check Label/Attack consistency
  2. replace +/-inf with NaN, then drop rows with missing values in required columns
  3. drop exact duplicate records (all columns incl. timestamps, IPs and ports, keep first)
  4. drop constant features (only feature columns; identifiers/labels are always kept)
  5. add the shared label taxonomy (Family) used for cross-dataset evaluation
  6. sort chronologically, downcast dtypes losslessly, write Parquet + a JSON report

Identifier columns (timestamps, IPs, ports) are kept: graph and sequence construction need them.
Rows that merely share feature values (e.g. identical DoS flows at different times) are NOT
duplicates, because they are distinct events in the temporal graph.

Usage:
    python src/cleaning.py <raw.csv> <out.parquet> <report.json>
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.parquet as pq

TIME_COLS = ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
ID_COLS = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"]
LABEL_COLS = ["Label", "Attack"]
META_COLS = TIME_COLS + ID_COLS + LABEL_COLS

# Shared taxonomy (proposal section 3). Keys are lower-cased raw attack names from both datasets.
FAMILIES = ["benign", "dos_ddos", "reconnaissance", "brute_force", "web_attack", "infiltration_botnet"]
FAMILY_MAP = {
    # NF-CSE-CIC-IDS2018-v3
    "benign": "benign",
    "dos_attacks-goldeneye": "dos_ddos", "dos_attacks-slowloris": "dos_ddos",
    "dos_attacks-slowhttptest": "dos_ddos", "dos_attacks-hulk": "dos_ddos",
    "ddos_attacks-loic-http": "dos_ddos", "ddos_attack-hoic": "dos_ddos", "ddos_attack-loic-udp": "dos_ddos",
    "ftp-bruteforce": "brute_force", "ssh-bruteforce": "brute_force",
    "brute_force_-web": "web_attack", "brute_force_-xss": "web_attack", "sql_injection": "web_attack",
    "infilteration": "infiltration_botnet", "infiltration": "infiltration_botnet", "bot": "infiltration_botnet",
    # NF-UNSW-NB15-v3 (mapped now so the same code runs on the cross-dataset test set)
    "dos": "dos_ddos", "reconnaissance": "reconnaissance", "analysis": "reconnaissance",
    "fuzzers": "reconnaissance", "exploits": "infiltration_botnet", "backdoor": "infiltration_botnet",
    "shellcode": "infiltration_botnet", "worms": "infiltration_botnet", "generic": "dos_ddos",
}


def read_csv_downcast(path, block_mb=256):
    """Stream the CSV with pyarrow and downcast each batch losslessly to keep memory low."""
    parts = []
    reader = pv.open_csv(path, read_options=pv.ReadOptions(block_size=block_mb << 20))
    for batch in reader:
        df = batch.to_pandas()
        df.columns = [c.strip() for c in df.columns]
        for c in df.columns:
            if c in TIME_COLS:
                continue  # epoch ms needs int64
            if pd.api.types.is_integer_dtype(df[c]):
                df[c] = pd.to_numeric(df[c], downcast="integer")
            elif pd.api.types.is_float_dtype(df[c]):
                df[c] = pd.to_numeric(df[c], downcast="float")
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    # Re-downcast after concat (batches can pick different widths); then categorise strings.
    for c in df.columns:
        if c not in TIME_COLS and pd.api.types.is_integer_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="integer")
    for c in ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"]:
        df[c] = df[c].astype("category")
    return df


def clean_netflow(df, constant_cols=None):
    """Clean a NetFlow-v3 DataFrame. Returns (clean_df, report).

    constant_cols: pass the list computed on the training dataset when cleaning other data
    (e.g. an uploaded CSV in the Streamlit app) so every input ends up with the same schema.
    """
    rep = {"rows_in": int(len(df))}
    df.columns = [c.strip() for c in df.columns]
    feature_cols = [c for c in df.columns if c not in META_COLS]

    # 1. Label/Attack consistency
    is_benign = df["Attack"].astype(str).str.lower().eq("benign")
    bad = (df["Label"].astype(int) == 1) == is_benign
    rep["label_attack_mismatch"] = int(bad.sum())
    df["Label"] = (~is_benign).astype("int8")  # Attack is the more specific field; trust it

    # 2. inf -> NaN, drop rows missing required values
    num = df.select_dtypes(include="number").columns
    flt = [c for c in num if pd.api.types.is_float_dtype(df[c])]
    n_inf = 0
    for c in flt:
        m = np.isinf(df[c].to_numpy())
        n_inf += int(m.sum())
        if m.any():
            df.loc[m, c] = np.nan
    rep["inf_values_replaced"] = n_inf
    na_rows = df.isna().any(axis=1)
    rep["rows_with_missing_dropped"] = int(na_rows.sum())
    df = df.loc[~na_rows]

    # Report-only sanity checks (no rows removed; documented as data limitations)
    rep["sanity"] = {
        "end_before_start": int((df["FLOW_END_MILLISECONDS"] < df["FLOW_START_MILLISECONDS"]).sum()),
        "negative_numeric_values": int(sum((df[c] < 0).sum() for c in num)),
        "zero_in_pkts": int((df["IN_PKTS"] == 0).sum()) if "IN_PKTS" in df else None,
    }

    # 3. exact duplicates (64-bit row hash; collision probability ~1e-5 at 20M rows)
    h = pd.util.hash_pandas_object(df, index=False)
    dup = h.duplicated(keep="first").to_numpy()
    rep["exact_duplicates_dropped"] = int(dup.sum())
    rep["exact_duplicates_by_attack"] = {str(k): int(v) for k, v in df.loc[dup, "Attack"].value_counts().items() if v}
    df = df.loc[~dup]

    # Feature-level duplicates with conflicting labels: same flow statistics, different class.
    # Not removed (they are distinct events), but they bound achievable per-flow accuracy.
    fh = pd.util.hash_pandas_object(df[feature_cols], index=False)
    g = pd.DataFrame({"h": fh.to_numpy(), "a": df["Attack"].cat.codes.to_numpy()
                      if hasattr(df["Attack"], "cat") else df["Attack"].astype("category").cat.codes.to_numpy()})
    nun = g.groupby("h")["a"].nunique()
    conflict_h = nun.index[nun > 1]
    rep["feature_duplicate_rows"] = int(fh.duplicated(keep=False).sum())
    rep["feature_vectors_with_conflicting_labels"] = int(len(conflict_h))
    rep["rows_in_conflicting_feature_vectors"] = int(g["h"].isin(conflict_h).sum())

    # 4. constant features
    if constant_cols is None:
        constant_cols = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]
    rep["constant_features_dropped"] = constant_cols
    df = df.drop(columns=[c for c in constant_cols if c in df.columns])

    # 5. taxonomy
    raw = df["Attack"].astype(str).str.strip().str.lower()
    fam = raw.map(FAMILY_MAP)
    rep["unmapped_attack_names"] = sorted(raw[fam.isna()].unique().tolist())
    df["Family"] = pd.Categorical(fam.fillna("unknown"), categories=FAMILIES + ["unknown"])

    # 6. chronological order (stable, so original order breaks ties)
    df = df.sort_values("FLOW_START_MILLISECONDS", kind="stable").reset_index(drop=True)
    rep["rows_out"] = int(len(df))
    rep["feature_columns"] = [c for c in df.columns if c not in META_COLS + ["Family"]]
    return df, rep


def describe(df):
    ts = pd.to_datetime(df["FLOW_START_MILLISECONDS"], unit="ms")
    day = ts.dt.strftime("%Y-%m-%d (%a)")
    per_day = pd.crosstab(day, df["Attack"].astype(str))
    return {
        "time_range_utc": [str(ts.iloc[0]), str(ts.iloc[-1])],
        "attack_counts": {str(k): int(v) for k, v in df["Attack"].value_counts().items()},
        "family_counts": {str(k): int(v) for k, v in df["Family"].value_counts().items()},
        "per_day_attack_counts": {d: {a: int(v) for a, v in r.items() if v} for d, r in per_day.iterrows()},
        "n_unique_src_ip": int(df["IPV4_SRC_ADDR"].nunique()),
        "n_unique_dst_ip": int(df["IPV4_DST_ADDR"].nunique()),
        "memory_gb": round(df.memory_usage(deep=True).sum() / 1e9, 2),
    }


def main(src, out, report_path):
    t0 = time.time()
    df = read_csv_downcast(src)
    print(f"loaded {len(df):,} rows in {time.time()-t0:.0f}s, "
          f"{df.memory_usage(deep=True).sum()/1e9:.1f} GB", flush=True)
    df, rep = clean_netflow(df)
    print(f"cleaned in {time.time()-t0:.0f}s", flush=True)
    rep["summary"] = describe(df)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, out, compression="zstd", row_group_size=1_000_000)
    rep["output"] = out
    with open(report_path, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("summary", "feature_columns")}, indent=1))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(*sys.argv[1:4])
