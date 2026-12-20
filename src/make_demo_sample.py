"""Cut a small NetFlow CSV out of the *test* period for the live demo (the models never trained on these flows).

For every requested attack it takes the test window with the most flows of that attack and the windows just
before it, which the Temporal Graph Transformer uses as context. The choice depends on labels only, never on
what the models predict.

Usage:
    python src/make_demo_sample.py data/processed/NF-CICIDS2018-v3_clean.parquet \
        data/processed/windows_60s_splits.parquet data/demo/demo_flows.csv
"""
import argparse
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from graphs import TIME, load_windows
from splits import WINDOW_MS


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clean_parquet")
    ap.add_argument("windows_parquet")
    ap.add_argument("out_csv")
    ap.add_argument("--attacks", nargs="+",
                    default=["SSH-Bruteforce", "DoS_attacks-Slowloris", "Brute_Force_-Web"])
    ap.add_argument("--windows", type=int, default=4, help="consecutive windows per attack, the attack peak last")
    a = ap.parse_args()

    test = load_windows(a.windows_parquet).query("split == 'test'").index
    pf = pq.ParquetFile(a.clean_parquet)
    t = pf.read(columns=[TIME, "Attack"]).to_pandas()
    t["window"] = t[TIME] // WINDOW_MS
    t = t[t["window"].isin(test)]
    keep = set()
    for name in a.attacks:
        n = t.loc[t["Attack"].astype(str) == name, "window"].value_counts()
        if n.empty:
            raise SystemExit(f"{name!r} does not occur in the test period")
        peak = int(n.index[0])
        keep |= {w for w in range(peak - a.windows + 1, peak + 1) if w in test}
        print(f"{name}: peak window {pd.to_datetime(peak * WINDOW_MS, unit='ms')} with {n.iloc[0]:,} attack flows")
    lo, hi = min(keep) * WINDOW_MS, (max(keep) + 1) * WINDOW_MS
    parts = []
    for b in pf.iter_batches(batch_size=500_000):
        start = b.column(TIME)
        b = b.filter(pc.and_(pc.greater_equal(start, lo), pc.less(start, hi))).to_pandas()
        parts.append(b[(b[TIME] // WINDOW_MS).isin(keep)])
    df = pd.concat(parts).drop(columns=["Family"], errors="ignore")
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    print(f"{len(df):,} flows in {len(keep)} windows -> {a.out_csv}")
    print(df["Attack"].astype(str).value_counts().to_string())


if __name__ == "__main__":
    main()
