"""Building blocks written from scratch (the proposal requires hand-written attention, no nn.MultiheadAttention)."""
import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention with h heads: softmax(Q K^T / sqrt(d_k)) V, then an output projection."""

    def __init__(self, d, heads, dropout=0.0):
        super().__init__()
        if d % heads:
            raise ValueError("d must be divisible by heads")
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.keep_weights = False  # set True to keep the last attention map (qualitative analysis)
        self.weights = None

    def forward(self, x, pad_mask=None, attn_mask=None):
        """x [B, T, d]; pad_mask [B, T] True = padding key; attn_mask [T, T] True = query may not see key."""
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)  # each [B, h, T, dk]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)  # [B, h, T, T]
        neg = torch.finfo(scores.dtype).min  # finite, so fully masked (padding) rows give no NaN
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, neg)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, None, None, :], neg)
        w = torch.softmax(scores, dim=-1)
        if self.keep_weights:
            self.weights = w.detach()
        out = (self.drop(w) @ v).transpose(1, 2).reshape(B, T, self.h * self.dk)
        return self.out(out)


class FeedForward(nn.Sequential):
    def __init__(self, d_in, d_out, hidden=None, dropout=0.0):
        hidden = hidden or 2 * d_out
        super().__init__(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block: x + MHA(LN(x)), then x + FFN(LN(x))."""

    def __init__(self, d, heads, dropout=0.1, ff_mult=4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads, dropout)
        self.ff = FeedForward(d, d, ff_mult * d, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None, attn_mask=None):
        x = x + self.drop(self.attn(self.ln1(x), pad_mask, attn_mask))
        return x + self.drop(self.ff(self.ln2(x)))


def scatter_sum(src, index, n):
    """Sum rows of src into n groups. Accumulates in fp32: under mixed precision a busy host (a DDoS victim gets
    ~10k flows per window) would overflow or lose precision in fp16."""
    out = torch.zeros((n,) + src.shape[1:], dtype=torch.float32, device=src.device)
    return out.index_add_(0, index, src.float())


def scatter_mean(src, index, n, count=None):
    if count is None:
        count = scatter_sum(torch.ones_like(index, dtype=torch.float32), index, n)
    mean = scatter_sum(src, index, n) / count.float().clamp(min=1).unsqueeze(-1)
    return mean.to(src.dtype)


def to_dense(x, group, n_groups):
    """Pack rows of x grouped by a sorted group index into [n_groups, max_size, d] plus a padding mask."""
    count = torch.bincount(group, minlength=n_groups)
    start = torch.cumsum(count, 0) - count
    slot = torch.arange(len(group), device=x.device) - start[group]
    size = int(count.max()) if len(group) else 1
    dense = x.new_zeros((n_groups, size) + x.shape[1:])
    dense[group, slot] = x
    pad = torch.ones(n_groups, size, dtype=torch.bool, device=x.device)
    pad[group, slot] = False
    return dense, pad, slot
