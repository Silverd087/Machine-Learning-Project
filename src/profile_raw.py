"""Pass 1: stream the raw CSV and profile it (no data is modified)."""
import sys, json, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pv

path = sys.argv[1]
t0 = time.time()
reader = pv.open_csv(path, read_options=pv.ReadOptions(block_size=256 << 20))
n = 0; stats = {}; hashes = []; attack_counts = {}; label_counts = {}
tmin, tmax = np.inf, -np.inf; nonmono = 0; prev_last = None
for batch in reader:
    df = batch.to_pandas()
    df.columns = [c.strip() for c in df.columns]
    n += len(df)
    for c in df.columns:
        s = df[c]; st = stats.setdefault(c, {"dtype": str(s.dtype), "nan": 0, "inf": 0, "neg": 0, "min": None, "max": None, "uniq": set()})
        st["nan"] += int(s.isna().sum())
        if pd.api.types.is_numeric_dtype(s):
            v = s.to_numpy(dtype="float64", na_value=np.nan)
            st["inf"] += int(np.isinf(v).sum()); st["neg"] += int((v < 0).sum())
            f = v[np.isfinite(v)]
            if f.size:
                st["min"] = float(f.min()) if st["min"] is None else min(st["min"], float(f.min()))
                st["max"] = float(f.max()) if st["max"] is None else max(st["max"], float(f.max()))
        if len(st["uniq"]) <= 50: st["uniq"].update(s.dropna().unique()[:100].tolist())
    for k, v in df["Attack"].value_counts().items(): attack_counts[k] = attack_counts.get(k, 0) + int(v)
    for k, v in df["Label"].value_counts().items(): label_counts[int(k)] = label_counts.get(int(k), 0) + int(v)
    ts = df["FLOW_START_MILLISECONDS"].to_numpy()
    tmin, tmax = min(tmin, ts.min()), max(tmax, ts.max())
    nonmono += int((np.diff(ts) < 0).sum()) + (int(ts[0] < prev_last) if prev_last is not None else 0); prev_last = ts[-1]
    hashes.append(pd.util.hash_pandas_object(df, index=False).to_numpy())
    feat = df.drop(columns=["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "Label", "Attack"])
    print(f"{n:,} rows  {time.time()-t0:.0f}s", flush=True)

h = np.concatenate(hashes)
out = {"rows": n, "exact_duplicate_rows": int(n - np.unique(h).size), "attack_counts": attack_counts,
       "label_counts": label_counts, "ts_min": int(tmin), "ts_max": int(tmax),
       "ts_min_utc": str(pd.to_datetime(tmin, unit="ms")), "ts_max_utc": str(pd.to_datetime(tmax, unit="ms")),
       "non_monotonic_start_ts": nonmono, "columns": {}}
for c, st in stats.items():
    u = st.pop("uniq"); st["n_unique_capped"] = len(u) if len(u) <= 50 else ">50"
    if len(u) <= 5: st["values"] = [str(x) for x in list(u)[:5]]
    out["columns"][c] = st
json.dump(out, open(sys.argv[2], "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != "columns"}, indent=1, default=str))
