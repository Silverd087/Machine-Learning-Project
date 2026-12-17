"""Neural baselines (proposal section 5), trained and evaluated by train_tgt.py --model ... on the same chunks.

- BiLSTMBaseline: the same windowed sequences without the graph. Each flow is embedded on its own, a window is
  the mean of its flow embeddings, a bidirectional LSTM runs over the windows of a chunk, and every flow is
  classified from [its embedding, its window's LSTM state].
- FlowTransformer: one flow at a time, with no graph and no temporal context. Each feature becomes a token
  (numeric value times a learned vector plus a bias, categorical codes through embeddings), a [CLS] token is
  prepended, and hand-written Transformer blocks attend across the feature tokens of the flow.
"""
import torch
from torch import nn

from layers import FeedForward, TransformerBlock, scatter_mean


class FlowEncoder(nn.Module):
    def __init__(self, n_num, cat_cardinality, d, n_cat, use_time=True):
        super().__init__()
        self.num = nn.Linear(n_num, d)
        self.cat = nn.ModuleList(nn.Embedding(k, d) for k in cat_cardinality[:n_cat])
        self.time = nn.Linear(1, d) if use_time else None
        self.out = nn.Sequential(nn.GELU(), nn.LayerNorm(d))

    def forward(self, b):
        e = self.num(b["x_num"])
        if self.time is not None:
            e = e + self.time(b["t_rel"].unsqueeze(-1))
        for j, emb in enumerate(self.cat):
            e = e + emb(b["x_cat"][:, j])
        return self.out(e)


class BiLSTMBaseline(nn.Module):
    def __init__(self, n_num, cat_cardinality, n_classes, d=128, layers=2, dropout=0.1, use_port_bucket=False):
        super().__init__()
        n_cat = len(cat_cardinality) if use_port_bucket else len(cat_cardinality) - 1
        self.enc = FlowEncoder(n_num, cat_cardinality, d, n_cat)
        self.ff = FeedForward(d, d, 2 * d, dropout)
        self.lstm = nn.LSTM(d + 1, d, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d, n_classes))

    def forward(self, b):
        e = self.enc(b)
        e = e + self.ff(e)
        n_win = b["win_seq"].shape[0]
        w = scatter_mean(e, b["edge_win"], n_win)
        n_edges = torch.bincount(b["edge_win"], minlength=n_win).to(w.dtype)
        w = torch.cat([w, torch.log1p(n_edges).unsqueeze(-1)], -1)
        B, L = b["n_seq"], b["seq_len"]
        seq = w.new_zeros(B, L, w.shape[-1])
        seq[b["win_seq"], b["win_pos"]] = w
        lengths = torch.bincount(b["win_seq"], minlength=B).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(seq.float(), lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=L)
        ctx = out[b["win_seq"], b["win_pos"]].to(e.dtype)
        return {"logits": self.head(torch.cat([e, ctx[b["edge_win"]]], -1))}


class FlowTransformer(nn.Module):
    def __init__(self, n_num, cat_cardinality, n_classes, d=64, heads=4, layers=2, dropout=0.1,
                 use_port_bucket=False, max_flows_per_pass=4096):
        super().__init__()
        n_cat = len(cat_cardinality) if use_port_bucket else len(cat_cardinality) - 1
        self.w = nn.Parameter(torch.randn(n_num, d) * 0.1)
        self.bias = nn.Parameter(torch.zeros(n_num, d))
        self.cat = nn.ModuleList(nn.Embedding(k, d) for k in cat_cardinality[:n_cat])
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList(TransformerBlock(d, heads, dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))
        self.max_flows_per_pass = max_flows_per_pass

    def _forward(self, x_num, x_cat):
        tok = x_num.unsqueeze(-1) * self.w + self.bias  # [E, F, d]
        cats = [emb(x_cat[:, j]).unsqueeze(1) for j, emb in enumerate(self.cat)]
        tok = torch.cat([self.cls.expand(len(x_num), -1, -1), tok] + cats, 1)
        for blk in self.blocks:
            tok = blk(tok)
        return self.head(tok[:, 0])

    def forward(self, b):
        x_num, x_cat = b["x_num"], b["x_cat"]
        if self.training or len(x_num) <= self.max_flows_per_pass:
            return {"logits": self._forward(x_num, x_cat)}
        step = self.max_flows_per_pass  # bound attention memory at inference
        return {"logits": torch.cat([self._forward(x_num[i:i + step], x_cat[i:i + step])
                                     for i in range(0, len(x_num), step)])}
