"""Graph construction (proposal section 4): one directed multigraph per 60 s window.

Nodes are the hosts (IPv4 addresses) active in a window; every NetFlow record is an edge src -> dst that keeps
its full scaled feature vector, so per-flow statistics are not averaged away during message passing. Nodes are
anonymous: the model never sees an IP or a raw port (EDA 6.8). The host id of each node is stored only to turn
per-flow predictions into host-level alerts.

build_store() streams the cleaned Parquet twice (vocabularies, then arrays) and writes flat .npy files, so the
19.5M-flow dataset is built in bounded memory (one batch plus the window that straddles two batches) and is
later read window by window through memory maps:

  x_num.npy      float16 [N, F]  log1p + standard-scaled numeric features (scaler fit on train)
  x_cat.npy      int16   [N, 3]  PROTOCOL and L7_PROTO vocabulary index (0 = not seen in train), dst-port bucket
  t_rel.npy      float16 [N]     start offset of the flow inside its window, in [0, 1)
  src.npy        int32   [N]     source node, indexed locally inside the flow's window
  dst.npy        int32   [N]     destination node, same indexing
  y_attack.npy   int8    [N]     attack class (index into meta["classes"], 0 = Benign)
  y_family.npy   int8    [N]     family (index into meta["families"])
  row.npy        int64   [N]     row of the flow in the cleaned Parquet, to join predictions back
  node_host.npy  int32   [M]     global host id of every node (hosts.json maps id -> IP)
  flow_ptr.npy   int64   [W+1]   flows of window i are rows flow_ptr[i]:flow_ptr[i+1]
  node_ptr.npy   int64   [W+1]   nodes of window i are node_ptr[i]:node_ptr[i+1]
  windows.parquet               one row per window: window, day, split, segment, n_flows, n_nodes, attack_flows
  meta.json                     feature names, vocabularies, class and family names, build settings

A *segment* is a maximal run of windows of one split with no pause longer than max_gap_windows. Sequences
(sequences.py) never cross a segment, so they never cross a train/val/test boundary or a gap window.

Usage:
    python src/graphs.py data/processed/NF-CICIDS2018-v3_clean.parquet data/processed/windows_60s_splits.parquet \
        data/processed/scaler_log1p_standard.json data/graphs/cicids2018 [--days 2018-02-14,2018-02-15]
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from cleaning import FAMILIES, FAMILY_MAP
from preprocess import CATEGORICAL, LogStandardScaler
from splits import WINDOW_MS

TIME = "FLOW_START_MILLISECONDS"
PORT_BUCKETS = ["well_known", "registered", "dynamic"]  # <1024, <49152, rest (IANA ranges)
SPLITS = ["train", "val", "test", "gap"]


def port_bucket(port):
    port = np.asarray(port)
    return np.where(port < 1024, 0, np.where(port < 49152, 1, 2)).astype(np.int16)


class _Vocab:
    """Grows a string -> id map; ids are assigned in order of first sight."""

    def __init__(self):
        self.index = {}

    def __call__(self, values):
        idx = self.index
        return np.fromiter((idx.setdefault(v, len(idx)) for v in values), np.int64, len(values))

    def items(self):
        return list(self.index)


def _dict_codes(col, mapper):
    """Map a string column (plain or dictionary-encoded) through mapper(np.ndarray[str]) -> int ids."""
    out = []
    for ch in col.chunks:
        if not pa.types.is_dictionary(ch.type):
            ch = pc.dictionary_encode(ch)
        codes = np.asarray(mapper(ch.dictionary.to_numpy(zero_copy_only=False).astype(str)), np.int64)
        out.append(codes[ch.indices.to_numpy(zero_copy_only=False)])
    return np.concatenate(out) if out else np.empty(0, np.int64)


def _window_positions(win_ids, w):
    """Position of each window id w in the sorted array win_ids, or -1 when absent."""
    i = np.searchsorted(win_ids, w)
    i_c = np.minimum(i, len(win_ids) - 1)
    return np.where(win_ids[i_c] == w, i_c, -1)


def _lookup(vocab, values):
    """Index of values in a sorted vocabulary, shifted by one; 0 for values not in the vocabulary."""
    if len(vocab) == 0:
        return np.zeros(len(values), np.int16)
    i_c = np.minimum(np.searchsorted(vocab, values), len(vocab) - 1)
    hit = vocab[i_c] == values
    return np.where(hit, i_c + 1, 0).astype(np.int16)


def windows_from_parquet(pf, split="test", batch_rows=500_000):
    """Window table for a dataset used only for evaluation (e.g. NF-UNSW-NB15-v3 in E3): every window in one split."""
    parts = []
    for b in pf.iter_batches(batch_size=batch_rows, columns=[TIME, "Label"]):
        w = b.column(TIME).to_numpy(zero_copy_only=False) // WINDOW_MS
        lab = b.column("Label").to_numpy(zero_copy_only=False).astype(np.int64)
        parts.append(pd.DataFrame({"w": w, "lab": lab}).groupby("w")["lab"].agg(flows="size", attack_flows="sum"))
    win = pd.concat(parts).groupby(level=0).sum()
    win["day"] = pd.to_datetime(win.index * WINDOW_MS, unit="ms").strftime("%Y-%m-%d")
    win["episode"] = -1
    win["split"] = split
    win.index.name = "window"
    return win


def scaler_from_meta(meta):
    """The scaler a store was built with (kept in meta.json, hence in every checkpoint)."""
    s = LogStandardScaler()
    st = meta["scaler_stats"]
    s.cols, s.mean_, s.std_ = st["cols"], st["mean"], st["std"]
    return s


def load_windows(path, days=None):
    win = path if isinstance(path, pd.DataFrame) else pd.read_parquet(path)
    if "window" in win.columns:
        win = win.set_index("window")
    win = win.sort_index()
    if days:
        win = win[win["day"].isin(days)]
    return win


def _scan(pf, win, batch_rows):
    """Pass 1: kept-row count, attack names, and PROTOCOL / L7_PROTO vocabularies from training flows only."""
    win_ids = win.index.to_numpy()
    is_train = (win["split"] == "train").to_numpy()
    n, attacks, vocab = 0, set(), {c: [] for c in CATEGORICAL}
    for b in pf.iter_batches(batch_size=batch_rows, columns=[TIME, "Attack"] + CATEGORICAL):
        pos = _window_positions(win_ids, b.column(TIME).to_numpy(zero_copy_only=False) // WINDOW_MS)
        keep = pos >= 0
        n += int(keep.sum())
        # classes from every row, not only kept ones, so a --days subset keeps the full store's class indices
        attacks.update(pc.unique(b.column("Attack")).cast(pa.string()).to_pylist())
        tr = keep & is_train[np.maximum(pos, 0)]
        for c in CATEGORICAL:
            vocab[c].append(np.unique(b.column(c).to_numpy(zero_copy_only=False)[tr]))
    vocab = {c: np.unique(np.concatenate(v)) if v else np.array([]) for c, v in vocab.items()}
    benign = [a for a in attacks if a.lower() == "benign"]
    classes = benign + sorted(a for a in attacks if a.lower() != "benign")
    return n, classes, vocab


def build_store(clean_path, windows_path, scaler_path, out_dir, days=None, batch_rows=500_000,
                max_gap_windows=5, reference=None, split_all="test"):
    """Write a graph store. windows_path=None puts every window in split `split_all` (evaluation-only data);
    reference = another store whose PROTOCOL / L7_PROTO vocabularies are reused (same model inputs)."""
    t0 = time.time()
    out = Path(out_dir)
    if out.exists():
        if any(out.iterdir()) and not (out / "meta.json").exists():
            raise FileExistsError(f"{out} exists and is not a graph store; refusing to overwrite it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    pf = pq.ParquetFile(clean_path)
    win = load_windows(windows_path if windows_path is not None else windows_from_parquet(pf, split_all, batch_rows),
                       days)
    scaler = scaler_path if isinstance(scaler_path, LogStandardScaler) else LogStandardScaler.load(scaler_path)
    win_ids = win.index.to_numpy()

    n, classes, vocab = _scan(pf, win, batch_rows)
    if reference is not None:
        ref = json.loads((Path(reference) / "meta.json").read_text())
        vocab = {c: np.array(ref["vocab"][c]) for c in CATEGORICAL}
    cls_id = {c: i for i, c in enumerate(classes)}
    fam_id = {f: i for i, f in enumerate(FAMILIES + ["unknown"])}
    F = len(scaler.cols)
    print(f"pass 1 done in {time.time() - t0:.0f}s: {n:,} flows in {len(win):,} windows, "
          f"{len(classes)} classes", flush=True)

    def mm(name, dtype, shape):
        return np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

    arr = {"x_num": mm("x_num", np.float16, (n, F)), "x_cat": mm("x_cat", np.int16, (n, 3)),
           "t_rel": mm("t_rel", np.float16, (n,)), "src": mm("src", np.int32, (n,)),
           "dst": mm("dst", np.int32, (n,)), "y_attack": mm("y_attack", np.int8, (n,)),
           "y_family": mm("y_family", np.int8, (n,)), "row": mm("row", np.int64, (n,))}
    hosts = _Vocab()
    node_host, done_windows, n_flows, n_nodes = [], [], [], []
    state = {"f": 0}

    def write(tbl):
        """Write a table holding only complete windows, sorted by start time."""
        m = tbl.num_rows
        if m == 0:
            return
        start = tbl.column(TIME).to_numpy()
        w = start // WINDOW_MS
        if np.any(np.diff(w) < 0):
            raise ValueError("cleaned Parquet is not sorted by FLOW_START_MILLISECONDS")
        uw, widx = np.unique(w, return_inverse=True)
        hs = _dict_codes(tbl.column("IPV4_SRC_ADDR"), hosts)
        hd = _dict_codes(tbl.column("IPV4_DST_ADDR"), hosts)
        # nodes = unique (window, host) pairs; sorted by window, so each window's nodes are contiguous
        key = np.concatenate([(widx.astype(np.int64) << 32) | hs, (widx.astype(np.int64) << 32) | hd])
        uniq, inv = np.unique(key, return_inverse=True)
        node_w = uniq >> 32
        first = np.searchsorted(node_w, np.arange(len(uw)))
        local = np.arange(len(uniq)) - first[node_w]
        f0, f1 = state["f"], state["f"] + m
        arr["src"][f0:f1] = local[inv[:m]]
        arr["dst"][f0:f1] = local[inv[m:]]
        arr["t_rel"][f0:f1] = (start - w * WINDOW_MS) / WINDOW_MS
        arr["x_num"][f0:f1] = scaler.transform(tbl.select(scaler.cols).to_pandas())
        arr["x_cat"][f0:f1, 0] = _lookup(vocab["PROTOCOL"], tbl.column("PROTOCOL").to_numpy())
        arr["x_cat"][f0:f1, 1] = _lookup(vocab["L7_PROTO"], tbl.column("L7_PROTO").to_numpy())
        arr["x_cat"][f0:f1, 2] = port_bucket(tbl.column("L4_DST_PORT").to_numpy())
        arr["y_attack"][f0:f1] = _dict_codes(tbl.column("Attack"), lambda v: [cls_id[x] for x in v])
        arr["y_family"][f0:f1] = _dict_codes(tbl.column("Family"), lambda v: [fam_id[x] for x in v])
        arr["row"][f0:f1] = tbl.column("_row").to_numpy()
        node_host.append((uniq & 0xFFFFFFFF).astype(np.int32))
        done_windows.append(uw)
        n_flows.append(np.bincount(widx, minlength=len(uw)))
        n_nodes.append(np.diff(np.r_[first, len(uniq)]))
        state["f"] = f1

    cols = [TIME, "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "Attack", "Family"] + CATEGORICAL + scaler.cols
    tail, row0 = None, 0
    for b in pf.iter_batches(batch_size=batch_rows, columns=cols):
        t = pa.Table.from_batches([b]).append_column("_row", pa.array(np.arange(row0, row0 + b.num_rows)))
        row0 += b.num_rows
        keep = _window_positions(win_ids, t.column(TIME).to_numpy() // WINDOW_MS) >= 0
        t = t.filter(pa.array(keep))
        if tail is not None:
            t = pa.concat_tables([tail, t])
        if t.num_rows == 0:
            tail = None
            continue
        w = t.column(TIME).to_numpy() // WINDOW_MS
        cut = int(np.searchsorted(w, w[-1]))  # the last window may continue in the next batch
        write(t.slice(0, cut))
        tail = t.slice(cut)
    if tail is not None:
        write(tail)
    assert state["f"] == n, f"wrote {state['f']} flows, expected {n}"
    for a in arr.values():
        a.flush()

    done = np.concatenate(done_windows)
    if not np.array_equal(done, win_ids):
        raise ValueError(f"windows in the Parquet ({len(done)}) do not match the window table ({len(win_ids)})")
    nf, nn = np.concatenate(n_flows), np.concatenate(n_nodes)
    np.save(out / "flow_ptr.npy", np.r_[0, np.cumsum(nf)].astype(np.int64))
    np.save(out / "node_ptr.npy", np.r_[0, np.cumsum(nn)].astype(np.int64))
    np.save(out / "node_host.npy", np.concatenate(node_host))

    split = win["split"].astype(str).to_numpy()
    new_seg = np.r_[True, (split[1:] != split[:-1]) | (np.diff(win_ids) > max_gap_windows)]
    is_attack = (np.asarray(arr["y_attack"]) > 0).astype(np.int64)
    attack_flows = np.add.reduceat(is_attack, np.r_[0, np.cumsum(nf)[:-1]])
    windows = pd.DataFrame({"window": win_ids, "day": win["day"].astype(str).to_numpy(), "split": split,
                            "segment": np.cumsum(new_seg) - 1, "n_flows": nf, "n_nodes": nn,
                            "attack_flows": attack_flows.astype(np.int64)})
    windows.to_parquet(out / "windows.parquet", index=False)
    with open(out / "hosts.json", "w") as f:
        json.dump(hosts.items(), f)
    meta = {"source": str(clean_path), "windows_table": str(windows_path) if isinstance(windows_path, (str, Path))
            else None, "scaler": str(scaler_path) if isinstance(scaler_path, (str, Path)) else None,
            "days": days, "window_ms": WINDOW_MS, "max_gap_windows": max_gap_windows,
            "n_flows": n, "n_windows": len(windows), "n_nodes": int(nn.sum()), "n_hosts": len(hosts.index),
            "numeric_features": scaler.cols, "categorical_features": CATEGORICAL + ["DST_PORT_BUCKET"],
            "cat_cardinality": [len(vocab["PROTOCOL"]) + 1, len(vocab["L7_PROTO"]) + 1, len(PORT_BUCKETS)],
            "vocab": {c: vocab[c].tolist() for c in CATEGORICAL}, "port_buckets": PORT_BUCKETS,
            "scaler_stats": {"cols": scaler.cols, "mean": scaler.mean_, "std": scaler.std_},
            "classes": classes, "families": FAMILIES + ["unknown"],
            "class_family": [FAMILY_MAP.get(c.strip().lower(), "unknown") for c in classes],
            "reference": str(reference) if reference is not None else None}
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"store written to {out} in {time.time() - t0:.0f}s: {n:,} flows, {int(nn.sum()):,} nodes, "
          f"{len(windows):,} windows, {windows['segment'].nunique()} segments", flush=True)
    return out


class GraphStore:
    """Read-only access to a store written by build_store (arrays are memory-mapped)."""

    ARRAYS = ["x_num", "x_cat", "t_rel", "src", "dst", "y_attack", "y_family", "row"]

    def __init__(self, root):
        self._open(Path(root))

    def __getstate__(self):  # DataLoader workers reopen the memory maps instead of pickling the arrays
        return {"root": self.root}

    def __setstate__(self, state):
        self._open(state["root"])

    def _open(self, root):
        self.root = root
        self.meta = json.loads((root / "meta.json").read_text())
        self.windows = pd.read_parquet(root / "windows.parquet")
        for a in self.ARRAYS:
            setattr(self, a, np.load(root / f"{a}.npy", mmap_mode="r"))
        self.flow_ptr = np.load(root / "flow_ptr.npy")
        self.node_ptr = np.load(root / "node_ptr.npy")
        self.node_host = np.load(root / "node_host.npy", mmap_mode="r")
        self.window_id = self.windows["window"].to_numpy()
        self.classes = self.meta["classes"]
        self.families = self.meta["families"]

    def __len__(self):
        return len(self.windows)

    def window(self, i):
        """Graph of window position i as plain numpy arrays."""
        a, b = self.flow_ptr[i], self.flow_ptr[i + 1]
        na, nb = self.node_ptr[i], self.node_ptr[i + 1]
        return {"pos": int(i), "window": int(self.window_id[i]), "n_nodes": int(nb - na),
                "x_num": np.asarray(self.x_num[a:b], np.float32), "x_cat": np.asarray(self.x_cat[a:b], np.int64),
                "t_rel": np.asarray(self.t_rel[a:b], np.float32),
                "src": np.asarray(self.src[a:b], np.int64), "dst": np.asarray(self.dst[a:b], np.int64),
                "y_attack": np.asarray(self.y_attack[a:b], np.int64),
                "y_family": np.asarray(self.y_family[a:b], np.int64),
                "row": np.asarray(self.row[a:b]), "node_host": np.asarray(self.node_host[na:nb], np.int64)}

    def positions(self, split):
        return np.flatnonzero(self.windows["split"].to_numpy() == split)

    def flow_index(self, split):
        """Store rows of every flow in a split (for per-flow models such as the RF / XGBoost baselines)."""
        pos = self.positions(split)
        return np.concatenate([np.arange(self.flow_ptr[p], self.flow_ptr[p + 1]) for p in pos]) if len(pos) \
            else np.empty(0, np.int64)

    def index_of_rows(self, rows):
        """Store index of cleaned-Parquet rows (the store keeps Parquet order, so row is sorted)."""
        return np.searchsorted(self.row, rows)

    def hosts_of(self, idx):
        """Window position, source host id and destination host id of store rows idx."""
        idx = np.asarray(idx)
        win = np.searchsorted(self.flow_ptr, idx, side="right") - 1
        base = self.node_ptr[win]
        return win, np.asarray(self.node_host[base + self.src[idx]]), np.asarray(self.node_host[base + self.dst[idx]])

    def hosts(self):
        return json.loads((self.root / "hosts.json").read_text())

    def class_counts(self, split="train"):
        idx = self.flow_index(split)
        return np.bincount(np.asarray(self.y_attack[idx], np.int64), minlength=len(self.classes))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clean_parquet")
    ap.add_argument("windows_parquet", help="window/split table from the preprocessing notebook, or 'none' to put "
                                            "every window in --split-all (evaluation-only dataset)")
    ap.add_argument("scaler_json")
    ap.add_argument("out_dir")
    ap.add_argument("--reference", help="store whose PROTOCOL / L7_PROTO vocabularies to reuse (cross-dataset)")
    ap.add_argument("--split-all", default="test")
    ap.add_argument("--days", help="comma-separated days (YYYY-MM-DD) to keep, for a development subset")
    ap.add_argument("--batch-rows", type=int, default=500_000)
    ap.add_argument("--max-gap-windows", type=int, default=5)
    a = ap.parse_args()
    build_store(a.clean_parquet, None if a.windows_parquet.lower() == "none" else a.windows_parquet,
                a.scaler_json, a.out_dir, days=a.days.split(",") if a.days else None, batch_rows=a.batch_rows,
                max_gap_windows=a.max_gap_windows, reference=a.reference, split_all=a.split_all)


if __name__ == "__main__":
    main()
