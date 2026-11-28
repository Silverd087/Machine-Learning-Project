"""Core Model A: Temporal Graph Transformer (proposal section 5), written from scratch.

Per window graph (hosts = nodes, flows = edges):
  1. edge encoder: scaled numeric features + PROTOCOL / L7_PROTO (/ optional dst-port bucket) embeddings
     + position of the flow inside its window
  2. anonymous node init: mean of a host's outgoing and incoming edge embeddings + log degrees (no IP identity)
  3. n_graph x [edge-gated message passing (edges updated from both endpoints, gated messages to dst and back
     to src), then multi-head self-attention over the hosts of the window]
  4. window readout: masked mean and max over hosts, mean over edges, log sizes
Across windows:
  5. n_temporal Transformer blocks over the L window embeddings of a chunk (causal by default, so a window
     only sees itself and earlier windows, as an online detector would)
Per flow:
  6. classifier on [edge embedding, src host, dst host, temporal context of the flow's window]

forward() returns logits [E, n_classes] and the flow embedding [E, d] (the fusion point for the multimodal
branch, Role D).
"""
import torch
from torch import nn

from layers import FeedForward, TransformerBlock, scatter_mean, scatter_sum, to_dense


class EdgeGatedLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln_e = nn.LayerNorm(3 * d)
        self.edge_ff = FeedForward(3 * d, d, 2 * d, dropout)
        self.gate = nn.Linear(d, 2 * d)
        self.msg_fwd = nn.Linear(2 * d, d)  # src -> dst
        self.msg_rev = nn.Linear(2 * d, d)  # dst -> src
        self.ln_n = nn.LayerNorm(3 * d)
        self.node_ff = FeedForward(3 * d, d, 2 * d, dropout)
        self.node_attn = TransformerBlock(d, heads, dropout)

    def forward(self, h, e, g):
        src, dst, n = g["src"], g["dst"], h.shape[0]
        hs, hd = h[src], h[dst]
        e = e + self.edge_ff(self.ln_e(torch.cat([hs, hd, e], -1)))
        g_fwd, g_rev = torch.sigmoid(self.gate(e)).chunk(2, -1)
        agg_in = scatter_mean(g_fwd * self.msg_fwd(torch.cat([hs, e], -1)), dst, n, g["deg_in"])
        agg_out = scatter_mean(g_rev * self.msg_rev(torch.cat([hd, e], -1)), src, n, g["deg_out"])
        h = h + self.node_ff(self.ln_n(torch.cat([h, agg_in, agg_out], -1)))
        dense, pad, slot = to_dense(h, g["node_win"], g["n_win"])
        dense = self.node_attn(dense, pad_mask=pad)
        return dense[g["node_win"], slot], e


class TemporalGraphTransformer(nn.Module):
    def __init__(self, n_num, cat_cardinality, n_classes, d=128, heads=4, n_graph=2, n_temporal=4,
                 max_len=64, dropout=0.1, causal=True, use_port_bucket=False):
        super().__init__()
        self.causal = causal
        self.n_cat = len(cat_cardinality) if use_port_bucket else len(cat_cardinality) - 1
        self.num = nn.Linear(n_num, d)
        self.cat = nn.ModuleList(nn.Embedding(k, d) for k in cat_cardinality[:self.n_cat])
        self.time = nn.Linear(1, d)
        self.edge_in = nn.Sequential(nn.GELU(), nn.LayerNorm(d))
        self.node_in = nn.Linear(2 * d + 2, d)
        self.graph = nn.ModuleList(EdgeGatedLayer(d, heads, dropout) for _ in range(n_graph))
        self.readout = nn.Sequential(nn.LayerNorm(3 * d + 2), nn.Linear(3 * d + 2, d))
        self.pos = nn.Embedding(max_len, d)
        self.dt = nn.Linear(1, d)
        self.temporal = nn.ModuleList(TransformerBlock(d, heads, dropout) for _ in range(n_temporal))
        self.ln_t = nn.LayerNorm(d)
        self.head_in = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, d), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(d, n_classes)

    def encode_edges(self, b):
        e = self.num(b["x_num"]) + self.time(b["t_rel"].unsqueeze(-1))
        for j, emb in enumerate(self.cat):
            e = e + emb(b["x_cat"][:, j])
        return self.edge_in(e)

    def forward(self, b):
        src, dst, n = b["src"], b["dst"], b["node_win"].shape[0]
        n_win = b["win_seq"].shape[0]
        ones = torch.ones_like(src, dtype=torch.float32)
        g = {"src": src, "dst": dst, "node_win": b["node_win"], "n_win": n_win,
             "deg_out": scatter_sum(ones, src, n), "deg_in": scatter_sum(ones, dst, n)}

        e = self.encode_edges(b)
        h = self.node_in(torch.cat([scatter_mean(e, src, n, g["deg_out"]), scatter_mean(e, dst, n, g["deg_in"]),
                                    torch.log1p(g["deg_out"]).unsqueeze(-1).to(e.dtype),
                                    torch.log1p(g["deg_in"]).unsqueeze(-1).to(e.dtype)], -1))
        for layer in self.graph:
            h, e = layer(h, e, g)

        # window embeddings
        dense, pad, _ = to_dense(h, b["node_win"], n_win)
        valid = (~pad).unsqueeze(-1).to(h.dtype)
        n_nodes = valid.sum(1).clamp(min=1)
        h_mean = (dense * valid).sum(1) / n_nodes
        h_max = dense.masked_fill(pad.unsqueeze(-1), torch.finfo(h.dtype).min).amax(1)
        h_max = torch.where(valid.sum(1) > 0, h_max, torch.zeros_like(h_max))  # empty window (all flows removed)
        n_edges = torch.bincount(b["edge_win"], minlength=n_win).to(h.dtype).unsqueeze(-1)
        e_mean = scatter_sum(e, b["edge_win"], n_win) / n_edges.clamp(min=1)
        w = self.readout(torch.cat([h_mean, h_max, e_mean, torch.log1p(n_nodes), torch.log1p(n_edges)], -1))

        # temporal Transformer over the windows of each chunk
        B, L = b["n_seq"], b["seq_len"]
        tok = w + self.pos(b["win_pos"]) + self.dt(torch.log1p(b["win_dt"]).unsqueeze(-1))
        seq = tok.new_zeros(B, L, tok.shape[-1])
        seq[b["win_seq"], b["win_pos"]] = tok
        pad_t = torch.ones(B, L, dtype=torch.bool, device=w.device)
        pad_t[b["win_seq"], b["win_pos"]] = False
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=w.device), 1) if self.causal else None
        for blk in self.temporal:
            seq = blk(seq, pad_mask=pad_t, attn_mask=causal)
        ctx = self.ln_t(seq)[b["win_seq"], b["win_pos"]]  # [W, d]

        z = self.head_in(torch.cat([e, h[src], h[dst], ctx[b["edge_win"]]], -1))
        return {"logits": self.head(z), "flow_emb": z, "win_emb": w}
