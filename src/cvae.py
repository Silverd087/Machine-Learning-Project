"""Core Model B: conditional variational autoencoder for unseen-attack detection (proposal section 5).

Trained on benign flows only. Input x = a flow's scaled numeric features and its PROTOCOL / L7_PROTO codes;
condition c = the flow's host context in its window (sequences.host_context: degrees, fan-in/out, flows on the
same host pair, leave-one-out mean features of the source's other outgoing and the destination's other
incoming flows). The context excludes the flow itself, so the decoder cannot copy x from c.

  encoder q(z | x, c) = N(mu, diag(sigma^2)),   prior p(z) = N(0, I),   decoder p(x | z, c)
  numeric features: Gaussian with unit variance (squared error), categorical codes: softmax (cross-entropy)

Anomaly score (higher = less like benign traffic), computed with z = mu:
  score = reconstruction NLL(x | mu, c) + KL(q(z | x, c) || p(z))
i.e. the negative ELBO: a reconstruction term plus a latent-likelihood term.
"""
import torch
import torch.nn.functional as F
from torch import nn


def _mlp(d_in, hidden, d_out, dropout):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, d_out))


class ConditionalVAE(nn.Module):
    def __init__(self, n_num, n_ctx, cat_cardinality, latent=16, hidden=256, d_cat=8, d_ctx=64, dropout=0.0):
        super().__init__()
        self.n_num, self.latent = n_num, latent
        self.cat_card = list(cat_cardinality)
        self.cat_emb = nn.ModuleList(nn.Embedding(k, d_cat) for k in self.cat_card)
        self.ctx = nn.Sequential(nn.Linear(n_ctx, d_ctx), nn.GELU(), nn.Linear(d_ctx, d_ctx))
        self.enc = _mlp(n_num + d_cat * len(self.cat_card) + d_ctx, hidden, 2 * latent, dropout)
        self.dec = _mlp(latent + d_ctx, hidden, n_num + sum(self.cat_card), dropout)

    def encode(self, x_num, x_cat, c):
        cats = [emb(x_cat[:, j]) for j, emb in enumerate(self.cat_emb)]
        mu, logvar = self.enc(torch.cat([x_num] + cats + [c], -1)).chunk(2, -1)
        return mu, logvar.clamp(-10, 10)

    def decode(self, z, c):
        out = self.dec(torch.cat([z, c], -1))
        return out[:, :self.n_num], out[:, self.n_num:].split(self.cat_card, -1)

    def terms(self, x_num, x_cat, ctx, sample=True):
        """Per-flow reconstruction NLL and KL divergence."""
        c = self.ctx(ctx)
        mu, logvar = self.encode(x_num, x_cat, c)
        mu, logvar = mu.float(), logvar.float()  # keep the loss terms in fp32 under mixed precision
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        x_hat, cat_logits = self.decode(z, c)
        recon = 0.5 * ((x_num.float() - x_hat.float()) ** 2).sum(-1)
        for j, lg in enumerate(cat_logits):
            recon = recon + F.cross_entropy(lg.float(), x_cat[:, j], reduction="none")
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(-1)
        return recon, kl

    def loss(self, x_num, x_cat, ctx, beta=1.0):
        recon, kl = self.terms(x_num, x_cat, ctx, sample=True)
        return (recon + beta * kl).mean(), recon.mean(), kl.mean()

    @torch.no_grad()
    def score(self, x_num, x_cat, ctx):
        recon, kl = self.terms(x_num, x_cat, ctx, sample=False)
        return recon + kl, recon, kl
