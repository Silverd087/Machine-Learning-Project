"""Sequence construction (proposal section 4): a sample is a chunk of up to L consecutive window graphs.

Chunks are cut inside a segment (graphs.py), so they never cross a split boundary, a gap window or a capture
pause. Each chunk *scores* a block of `stride` windows; the up to L - stride windows before the block are
context only. Every window of a split is scored exactly once, so per-flow metrics count every flow once.

- training: stride = L (no overlap), with a random offset per epoch so chunk borders move between epochs
- evaluation: stride < L (e.g. L // 2), so every scored window has at least L - stride windows of context

collate() packs several chunks into one disjoint batch graph (node and edge indices are offset per window),
in the style of PyTorch Geometric but without the dependency.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from layers import scatter_sum as _scatter_sum


EDGE_KEYS = ["x_num", "x_cat", "t_rel", "src", "dst", "y_attack", "y_family", "row"]


def make_chunks(windows, split, length, stride=None, offset=0):
    """Return [(window positions, score_from)] covering every window of `split` exactly once as scored."""
    stride = stride or length
    if not 1 <= stride <= length:
        raise ValueError("need 1 <= stride <= length")
    w = windows.reset_index(drop=True)
    chunks = []
    for _, seg in w[w["split"] == split].groupby("segment", sort=True):
        pos = seg.index.to_numpy()
        n = len(pos)
        off = offset % stride
        starts = list(range(off, n, stride))
        if off > 0 or not starts:
            starts = [0] + starts
        for k, b in enumerate(starts):
            e = starts[k + 1] if k + 1 < len(starts) else n
            c0 = max(0, e - length)
            chunks.append((pos[c0:e], b - c0))
    return chunks


def select_edges(g, keep):
    """Keep the flows keep (sorted indices) of a window graph and drop the nodes left without flows."""
    out = dict(g)
    for k in EDGE_KEYS:
        out[k] = g[k][keep]
    m = len(keep)
    used, inv = np.unique(np.r_[out["src"], out["dst"]], return_inverse=True)
    out["src"], out["dst"] = inv[:m].astype(np.int64), inv[m:].astype(np.int64)
    out["node_host"] = g["node_host"][used]
    out["n_nodes"] = len(used)
    return out


def subsample_window(g, max_edges, rng):
    """Uniformly keep max_edges flows of a window graph."""
    m = len(g["src"])
    if max_edges is None or m <= max_edges:
        return g
    return select_edges(g, np.sort(rng.choice(m, max_edges, replace=False)))


class WindowSequenceDataset(Dataset):
    def __init__(self, store, split, length=10, stride=None, random_offset=False, max_edges=None, seed=0,
                 drop_classes=None):
        """drop_classes: attack classes whose flows are removed from every window (held-out families, E4)."""
        self.store, self.split, self.length = store, split, length
        self.drop_classes = np.array(sorted(drop_classes or []), dtype=np.int64)
        self.stride = stride or length
        self.random_offset, self.max_edges, self.seed = random_offset, max_edges, seed
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch
        rng = np.random.default_rng((self.seed, epoch))
        offset = int(rng.integers(self.stride)) if self.random_offset else 0
        self.chunks = make_chunks(self.store.windows, self.split, self.length, self.stride, offset)

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, k):
        pos, score_from = self.chunks[k]
        rng = np.random.default_rng((self.seed, self.epoch, k))
        graphs = []
        for p in pos:
            g = self.store.window(p)
            if len(self.drop_classes):
                g = select_edges(g, np.flatnonzero(~np.isin(g["y_attack"], self.drop_classes)))
            graphs.append(subsample_window(g, self.max_edges, rng))
        return {"graphs": graphs, "score_from": score_from}


def collate(items):
    """Pack chunks into one batch.

    Edge-level: x_num [E, F], x_cat [E, C], t_rel [E], src/dst [E] (batch node index), edge_win [E],
                y_attack, y_family, row [E], scored [E] (flow belongs to a scored window)
    Node-level: node_win [N], node_host [N]
    Window-level: win_seq [W], win_pos [W] (position in its chunk), win_dt [W] (minutes since chunk start),
                  win_scored [W], store_pos [W]
    Batch-level: n_seq, seq_len
    """
    graphs, win_seq, win_pos, win_scored = [], [], [], []
    for s, it in enumerate(items):
        for p, g in enumerate(it["graphs"]):
            graphs.append(g)
            win_seq.append(s)
            win_pos.append(p)
            win_scored.append(p >= it["score_from"])
    n_nodes = np.array([g["n_nodes"] for g in graphs])
    n_edges = np.array([len(g["src"]) for g in graphs])
    node_off = np.r_[0, np.cumsum(n_nodes)[:-1]]
    edge_win = np.repeat(np.arange(len(graphs)), n_edges)
    cat = lambda k: torch.from_numpy(np.concatenate([g[k] for g in graphs]))  # noqa: E731
    win_scored = torch.tensor(win_scored)
    # minutes since the first window of the chunk (capture pauses inside a segment show up here)
    first = {s: it["graphs"][0]["window"] for s, it in enumerate(items)}
    win_dt = torch.tensor([g["window"] - first[s] for g, s in zip(graphs, win_seq)], dtype=torch.float32)
    edge_win_t = torch.from_numpy(edge_win)
    return {
        "x_num": cat("x_num"), "x_cat": cat("x_cat"), "t_rel": cat("t_rel"),
        "src": cat("src") + torch.from_numpy(node_off[edge_win]),
        "dst": cat("dst") + torch.from_numpy(node_off[edge_win]),
        "edge_win": edge_win_t, "y_attack": cat("y_attack"), "y_family": cat("y_family"), "row": cat("row"),
        "scored": win_scored[edge_win_t],
        "node_win": torch.from_numpy(np.repeat(np.arange(len(graphs)), n_nodes)),
        "node_host": cat("node_host"),
        "win_seq": torch.tensor(win_seq), "win_pos": torch.tensor(win_pos), "win_scored": win_scored,
        "win_dt": win_dt,
        "store_pos": torch.tensor([g["pos"] for g in graphs]),
        "n_seq": len(items), "seq_len": max(len(it["graphs"]) for it in items),
    }


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def host_context(batch):
    """Per-flow host context for the conditional VAE, computed from the window graph only.

    For flow s -> d: log degrees of s and d, distinct peers of s (fan-out) and d (fan-in), flows between the same
    pair, and the mean features of s's *other* outgoing flows and d's *other* incoming flows (leave-one-out, so
    the context never contains the flow being reconstructed). Returns [E, 7 + 2F].
    """
    x, src, dst = batch["x_num"].float(), batch["src"], batch["dst"]
    n = int(batch["node_win"].shape[0])
    ones = torch.ones_like(src, dtype=x.dtype)
    deg_out, deg_in = _scatter_sum(ones, src, n), _scatter_sum(ones, dst, n)
    pair, pair_inv, pair_cnt = torch.unique(src * n + dst, return_inverse=True, return_counts=True)
    fan_out = _scatter_sum(torch.ones_like(pair, dtype=x.dtype), pair // n, n)
    fan_in = _scatter_sum(torch.ones_like(pair, dtype=x.dtype), pair % n, n)
    k_out = (deg_out[src] - 1).clamp(min=0).unsqueeze(1)
    k_in = (deg_in[dst] - 1).clamp(min=0).unsqueeze(1)
    loo_out = (_scatter_sum(x, src, n)[src] - x) / k_out.clamp(min=1)
    loo_in = (_scatter_sum(x, dst, n)[dst] - x) / k_in.clamp(min=1)
    stats = torch.stack([deg_out[src], deg_in[src], deg_out[dst], deg_in[dst], fan_out[src], fan_in[dst],
                         pair_cnt[pair_inv].to(x.dtype)], dim=1)
    return torch.cat([torch.log1p(stats), loo_out, loo_in], dim=1)
