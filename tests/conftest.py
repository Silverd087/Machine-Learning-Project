import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleaning import FAMILY_MAP, FAMILIES  # noqa: E402
from graphs import build_store  # noqa: E402
from preprocess import LogStandardScaler  # noqa: E402
from splits import WINDOW_MS, assign_split, make_window_splits  # noqa: E402

NUMERIC = ["IN_BYTES", "OUT_BYTES", "IN_PKTS", "FLOW_DURATION_MILLISECONDS", "TCP_FLAGS"]


def synthetic_clean(seed=0):
    """Small cleaned-NetFlow table: 2 days, benign background, 3 attack episodes, a 20-minute capture pause."""
    rng = np.random.default_rng(seed)
    parts = []
    day0 = pd.Timestamp("2018-02-14 10:00").value // 10**6
    day1 = pd.Timestamp("2018-02-15 10:00").value // 10**6
    spans = [(day0, 0, 90), (day0, 110, 160), (day1, 0, 140)]  # (day start, first minute, last minute)
    hosts = [f"172.31.{i // 50}.{i % 50}" for i in range(120)]
    for base, m0, m1 in spans:
        for minute in range(m0, m1):
            n = int(rng.integers(5, 40))
            t = base + minute * WINDOW_MS + np.sort(rng.integers(0, WINDOW_MS, n))
            parts.append(pd.DataFrame({
                "FLOW_START_MILLISECONDS": t,
                "IPV4_SRC_ADDR": rng.choice(hosts, n), "IPV4_DST_ADDR": rng.choice(hosts, n),
                "L4_DST_PORT": rng.choice([22, 53, 80, 443, 8080, 50000], n), "Attack": "Benign"}))
    df = pd.concat(parts, ignore_index=True)
    episodes = [(day0, 20, 60, "FTP-BruteForce", "18.221.219.4", "172.31.69.25", 21),
                (day0, 120, 150, "SSH-Bruteforce", "13.58.98.64", "172.31.69.25", 22),
                (day1, 30, 120, "DoS_attacks-Hulk", "18.219.211.138", "172.31.69.28", 80)]
    att = []
    for base, m0, m1, name, s, d, port in episodes:
        n = (m1 - m0) * 8
        t = np.sort(rng.integers(base + m0 * WINDOW_MS, base + m1 * WINDOW_MS, n))
        att.append(pd.DataFrame({"FLOW_START_MILLISECONDS": t, "IPV4_SRC_ADDR": s, "IPV4_DST_ADDR": d,
                                 "L4_DST_PORT": port, "Attack": name}))
    df = pd.concat([df] + att, ignore_index=True)
    n = len(df)
    df["FLOW_END_MILLISECONDS"] = df["FLOW_START_MILLISECONDS"] + rng.integers(0, 5000, n)
    df["L4_SRC_PORT"] = rng.integers(1024, 65535, n)
    df["Label"] = (df["Attack"] != "Benign").astype("int8")
    for c in NUMERIC:
        df[c] = rng.lognormal(3, 2, n).round().astype("int64")
    # each attack gets its own feature signature, so models have something to learn (IPs are not features)
    for k, (*_, name, _s, _d, _p) in enumerate(episodes):
        m = (df["Attack"] == name).to_numpy()
        df.loc[m, "IN_BYTES"] = rng.lognormal(9 + 1.5 * k, 0.2, m.sum()).round().astype("int64")
        df.loc[m, "FLOW_DURATION_MILLISECONDS"] = rng.lognormal(1 + 2 * k, 0.2, m.sum()).round().astype("int64")
        df.loc[m, "TCP_FLAGS"] = 2 + 16 * k
    df["PROTOCOL"] = rng.choice([6, 17], n).astype("int16")
    df["L7_PROTO"] = rng.choice([7.0, 5.0, 91.178, 0.0], n)
    df = df.sort_values("FLOW_START_MILLISECONDS", kind="stable").reset_index(drop=True)
    for c in ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"]:
        df[c] = df[c].astype("category")
    fam = df["Attack"].astype(str).str.lower().map(FAMILY_MAP)
    df["Family"] = pd.Categorical(fam, categories=FAMILIES + ["unknown"])
    return df


@pytest.fixture(scope="session")
def source(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    df = synthetic_clean()
    win = make_window_splits(df)
    split = assign_split(df, win)
    # a protocol code that only appears outside training must map to the "unseen" index 0
    first_test = np.flatnonzero((split == "test"))[0]
    df.loc[first_test, "PROTOCOL"] = 47
    scaler = LogStandardScaler().fit(df.loc[(split == "train")], NUMERIC)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), d / "clean.parquet", row_group_size=500)
    win.to_parquet(d / "windows.parquet")
    scaler.save(d / "scaler.json")
    return {"dir": d, "df": df, "win": win, "split": split, "scaler": scaler, "first_test": first_test}


@pytest.fixture(scope="session")
def store_dir(source):
    d = source["dir"]
    return build_store(d / "clean.parquet", d / "windows.parquet", d / "scaler.json", d / "store", batch_rows=97)
