"""Exploratory data analysis on the cleaned NF-CSE-CIC-IDS2018-v3 Parquet file.

Writes figures to reports/eda/ and the numbers behind them to reports/eda/eda_stats.json.
Full data is used for counts, timeline and graph-window statistics; a stratified sample
(every row of small classes, capped per class) is used for distributions, correlation and MI.

Usage: python src/eda.py <clean.parquet> <out_dir>
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from sklearn.feature_selection import mutual_info_classif

from cleaning import META_COLS

SEED = 42
FAM_ORDER = ["benign", "dos_ddos", "brute_force", "infiltration_botnet", "web_attack"]
# Reference palette: categorical slots 1-4 in fixed order for attack families, neutral gray for benign.
FAM_COLOR = {"benign": "#898781", "dos_ddos": "#2a78d6", "brute_force": "#eb6834",
             "infiltration_botnet": "#1baf7a", "web_attack": "#eda100"}
INK, INK2, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
})


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)


def main(path, out):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    df = pd.read_parquet(path)
    df["Family"] = df["Family"].astype(str)
    feats = [c for c in df.columns if c not in META_COLS + ["Family"]]
    stats = {}
    print(f"loaded {len(df):,} rows in {time.time()-t0:.0f}s", flush=True)

    # ---------- 1. class distribution ----------
    ac = df.groupby("Attack", observed=True).agg(n=("Label", "size"), fam=("Family", "first")).sort_values("n")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(ac.index.astype(str), ac["n"], color=[FAM_COLOR[f] for f in ac["fam"]], height=0.7)
    ax.set_xscale("log"); ax.set_xlabel("flows (log scale)"); ax.grid(axis="y", visible=False)
    for i, v in enumerate(ac["n"]):
        ax.text(v * 1.15, i, f"{v:,}", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(right=ac["n"].max() * 8)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=FAM_COLOR[f]) for f in FAM_ORDER],
              labels=FAM_ORDER, loc="lower right", fontsize=8)
    ax.set_title("Flows per attack class (after cleaning)")
    save(fig, out, "01_class_distribution.png")
    stats["imbalance_ratio_benign_to_smallest"] = round(ac["n"].max() / ac["n"].min(), 1)

    # ---------- 2. timeline ----------
    hour = (df["FLOW_START_MILLISECONDS"] // 3_600_000).astype("int64")
    tl = pd.crosstab(hour, df["Family"])
    tl.index = pd.to_datetime(tl.index * 3_600_000, unit="ms")
    full = pd.date_range(tl.index.min(), tl.index.max(), freq="h")
    tl = tl.reindex(full, fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 4))
    for f in FAM_ORDER:
        if f in tl:
            ax.plot(tl.index, tl[f].replace(0, np.nan), lw=1.4 if f != "benign" else 1.0,
                    color=FAM_COLOR[f], label=f)
    ax.set_yscale("log"); ax.set_ylabel("flows per hour (log)")
    ax.set_title("When each attack family occurs (hourly, UTC) - attacks are confined to specific days")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    save(fig, out, "02_attack_timeline.png")
    act = {}
    for a, g in df[df["Label"] == 1].groupby("Attack", observed=True)["FLOW_START_MILLISECONDS"]:
        hrs = np.unique(g.to_numpy() // 3_600_000)
        act[str(a)] = {"first": str(pd.to_datetime(g.min(), unit="ms")),
                       "last": str(pd.to_datetime(g.max(), unit="ms")), "active_hours": int(hrs.size)}
    stats["attack_activity"] = act

    # ---------- stratified sample ----------
    cap = {"Benign": 400_000}
    parts = [g.sample(min(len(g), cap.get(str(a), 60_000)), random_state=SEED)
             for a, g in df.groupby("Attack", observed=True)]
    s = pd.concat(parts, ignore_index=True)
    stats["sample_rows"] = int(len(s))
    print(f"sample {len(s):,} rows", flush=True)

    # ---------- 3. structural zeros by protocol ----------
    proto_name = {6: "TCP", 17: "UDP", 1: "ICMP"}
    s["proto"] = s["PROTOCOL"].map(proto_name).fillna("other")
    stats["protocol_share_full"] = {proto_name.get(int(k), str(k)): round(v, 4)
                                    for k, v in df["PROTOCOL"].value_counts(normalize=True).items()}
    zero = s.groupby("proto")[feats].apply(lambda g: (g == 0).mean()).T
    zero = zero[[c for c in ["TCP", "UDP", "ICMP", "other"] if c in zero]]
    zero_all = (s[feats] == 0).mean().sort_values(ascending=False)
    stats["zero_fraction_overall"] = zero_all.round(3).to_dict()
    zero = zero.loc[zero_all.index]
    fig, ax = plt.subplots(figsize=(5.5, 11))
    im = ax.imshow(zero.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(len(zero))); ax.set_yticklabels(zero.index, fontsize=7)
    ax.set_xticks(range(zero.shape[1])); ax.set_xticklabels(zero.columns)
    ax.grid(False)
    for i in range(zero.shape[0]):
        for j in range(zero.shape[1]):
            v = zero.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6,
                    color="#ffffff" if v > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.4, label="fraction of flows equal to 0")
    ax.set_title("Zero values by protocol\n(structural 'not applicable' zeros, not missing data)")
    save(fig, out, "03_structural_zeros.png")

    # ---------- 4. feature distributions by family ----------
    key = ["IN_BYTES", "OUT_BYTES", "IN_PKTS", "FLOW_DURATION_MILLISECONDS", "SRC_TO_DST_AVG_THROUGHPUT",
           "LONGEST_FLOW_PKT", "TCP_WIN_MAX_IN", "TCP_FLAGS", "SRC_TO_DST_IAT_AVG", "MIN_TTL",
           "NUM_PKTS_UP_TO_128_BYTES", "L4_DST_PORT"]
    fig, axes = plt.subplots(3, 4, figsize=(13, 8))
    for ax, c in zip(axes.flat, key):
        v = np.log1p(s[c].astype("float64"))
        bins = np.linspace(0, v.max() + 1e-9, 50)
        for f in FAM_ORDER:
            x = v[s["Family"] == f]
            if len(x):
                ax.hist(x, bins=bins, density=True, histtype="step", lw=1.4, color=FAM_COLOR[f], label=f)
        ax.set_title(c, fontsize=8.5); ax.set_xlabel("log1p(value)", fontsize=7.5)
        ax.set_yticks([])
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Distributions of key features by family (log1p scale, density)", fontweight="bold")
    save(fig, out, "04_feature_distributions.png")
    skew = s[feats].astype("float64").skew().sort_values(ascending=False)
    stats["skewness_raw"] = skew.round(1).to_dict()
    stats["skewness_log1p"] = np.log1p(s[feats].astype("float64")).skew().round(1).to_dict()

    # ---------- 5. correlation (Spearman) ----------
    num = s[feats].astype("float64")
    num = num.loc[:, num.nunique() > 1]
    corr = num.rank().corr().fillna(0)
    link = hierarchy.linkage(1 - np.abs(corr.values[np.triu_indices(len(corr), 1)]), "average")
    order = hierarchy.leaves_list(link)
    cs = corr.iloc[order, order]
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cs.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cs))); ax.set_xticklabels(cs.columns, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(cs))); ax.set_yticklabels(cs.index, fontsize=6.5)
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.6, label="Spearman rho")
    ax.set_title("Feature correlation (Spearman, clustered)")
    save(fig, out, "05_correlation.png")
    up = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
    hi = up[up.abs() >= 0.95].sort_values(key=np.abs, ascending=False)
    stats["highly_correlated_pairs_ge_0.95"] = [[a, b, round(v, 3)] for (a, b), v in hi.items()]

    # ---------- 6. mutual information with the attack class ----------
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(s), size=min(200_000, len(s)), replace=False)
    X = num.iloc[idx]; y = s["Attack"].astype(str).iloc[idx]
    discrete = [X[c].nunique() < 300 for c in X.columns]
    mi = pd.Series(mutual_info_classif(X, y, discrete_features=discrete, random_state=SEED),
                   index=X.columns).sort_values()
    stats["mutual_information"] = mi.sort_values(ascending=False).round(4).to_dict()
    top = mi.tail(25)
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.barh(top.index, top.values, color="#2a78d6", height=0.7)
    ax.grid(axis="y", visible=False); ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlabel("mutual information with Attack class (nats)")
    ax.set_title("Top 25 features by mutual information")
    save(fig, out, "06_mutual_information.png")

    # ---------- 7. identifiers: attacker / victim IPs and ports ----------
    att = df[df["Label"] == 1]
    ipst = att.groupby("Attack", observed=True).agg(
        src_ips=("IPV4_SRC_ADDR", "nunique"), dst_ips=("IPV4_DST_ADDR", "nunique"),
        dst_ports=("L4_DST_PORT", "nunique"))
    top_port = att.groupby("Attack", observed=True)["L4_DST_PORT"].agg(
        lambda x: x.value_counts(normalize=True).head(3).round(3).to_dict())
    ipst["top_dst_ports"] = top_port
    stats["attack_identifiers"] = {str(k): {kk: (vv if isinstance(vv, dict) else int(vv)) for kk, vv in r.items()}
                                   for k, r in ipst.iterrows()}
    att_src = set(att["IPV4_SRC_ADDR"].astype(str).unique())
    ben = df[df["Label"] == 0]
    stats["benign_flows_from_attacker_src_ips"] = int(ben["IPV4_SRC_ADDR"].astype(str).isin(att_src).sum())
    stats["n_attacker_src_ips"] = len(att_src)

    # ---------- 8. graph-window statistics (60 s windows, full data) ----------
    w = (df["FLOW_START_MILLISECONDS"] // 60_000).to_numpy()
    # shared IP vocabulary so src and dst codes refer to the same host
    ip_dtype = pd.CategoricalDtype(df["IPV4_SRC_ADDR"].cat.categories.union(df["IPV4_DST_ADDR"].cat.categories))
    dst_cat = df["IPV4_DST_ADDR"].astype(str).astype(ip_dtype)
    src = df["IPV4_SRC_ADDR"].astype(str).astype(ip_dtype).cat.codes.to_numpy().astype("int64")
    dst = dst_cat.cat.codes.to_numpy().astype("int64")
    g = pd.DataFrame({"w": w, "src": src, "dst": dst, "lab": df["Label"].to_numpy()})
    win = g.groupby("w").agg(flows=("lab", "size"), attack_flows=("lab", "sum"))
    nodes = pd.concat([g[["w", "src"]].rename(columns={"src": "ip"}), g[["w", "dst"]].rename(columns={"dst": "ip"})])
    win["nodes"] = nodes.drop_duplicates().groupby("w").size()
    win["edges_unique_pairs"] = g[["w", "src", "dst"]].drop_duplicates().groupby("w").size()
    win["has_attack"] = win["attack_flows"] > 0
    q = win[["flows", "nodes", "edges_unique_pairs"]].describe(percentiles=[.5, .9, .99]).round(1)
    stats["windows_60s"] = {"n_windows": int(len(win)), "windows_with_attack": int(win["has_attack"].sum()),
                            "attack_flow_share_in_attack_windows": round(
                                float(win.loc[win.has_attack, "attack_flows"].sum() / win.loc[win.has_attack, "flows"].sum()), 3),
                            "describe": q.to_dict()}
    # fan-out: distinct destinations per source host per window
    fo = g.groupby(["w", "src"]).agg(fanout=("dst", "nunique"), lab=("lab", "max"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, c, t in zip(axes[:2], ["flows", "nodes"], ["flows per 60 s window", "hosts (nodes) per 60 s window"]):
        for h, col, lbl in [(False, FAM_COLOR["benign"], "benign-only windows"), (True, "#e34948", "windows with attacks")]:
            x = win.loc[win.has_attack == h, c]
            ax.hist(np.log10(x), bins=60, histtype="step", lw=1.4, color=col, density=True, label=lbl)
        ax.set_xlabel("log10(count)"); ax.set_title(t); ax.set_yticks([])
    axes[0].legend(fontsize=7.5)
    ax = axes[2]
    for h, col, lbl in [(0, FAM_COLOR["benign"], "benign hosts"), (1, "#e34948", "hosts sending attack flows")]:
        x = fo.loc[fo.lab == h, "fanout"]
        ax.hist(np.log10(x), bins=50, histtype="step", lw=1.4, color=col, density=True, label=lbl)
    ax.set_xlabel("log10(distinct destinations)"); ax.set_title("source fan-out per 60 s window")
    ax.set_yticks([]); ax.legend(fontsize=7.5)
    save(fig, out, "07_graph_windows.png")
    stats["fanout_quantiles"] = {("attack" if h else "benign"): fo.loc[fo.lab == h, "fanout"].quantile(
        [.5, .9, .99]).round(1).to_dict() for h in (0, 1)}

    with open(os.path.join(out, "eda_stats.json"), "w") as f:
        json.dump(stats, f, indent=1, default=str)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(*sys.argv[1:3])
