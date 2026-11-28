import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from graphs import GraphStore
from layers import MultiHeadAttention
from sequences import WindowSequenceDataset, collate
from tgt import TemporalGraphTransformer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def store(store_dir):
    return GraphStore(store_dir)


def model_for(store, **kw):
    torch.manual_seed(0)
    m = store.meta
    return TemporalGraphTransformer(len(m["numeric_features"]), m["cat_cardinality"], len(m["classes"]),
                                    d=32, heads=4, n_graph=2, n_temporal=2, max_len=8, **kw).eval()


def test_attention_matches_reference():
    torch.manual_seed(0)
    att = MultiHeadAttention(16, 4).eval()
    x = torch.randn(3, 5, 16)
    pad = torch.tensor([[False] * 5, [False] * 3 + [True] * 2, [False] * 4 + [True]])
    causal = torch.triu(torch.ones(5, 5, dtype=torch.bool), 1)
    q, k, v = att.qkv(x).view(3, 5, 3, 4, 4).permute(2, 0, 3, 1, 4)
    allowed = ~(causal[None, None] | pad[:, None, None, :])
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    ref = att.out(ref.transpose(1, 2).reshape(3, 5, 16))
    torch.testing.assert_close(att(x, pad, causal), ref, rtol=1e-5, atol=1e-5)


def test_forward_and_backward(store):
    ds = WindowSequenceDataset(store, "train", length=4)
    b = collate([ds[0], ds[1]])
    model = model_for(store).train()
    out = model(b)
    assert out["logits"].shape == (len(b["src"]), len(store.classes))
    loss = F.cross_entropy(out["logits"], b["y_attack"])
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def _chunk(store, length=4):
    ds = WindowSequenceDataset(store, "train", length=length)
    return next(ds[i] for i in range(len(ds)) if len(ds[i]["graphs"]) == length)


@torch.no_grad()
def test_causal_windows_do_not_see_the_future(store):
    item = _chunk(store)
    b = collate([item])
    b2 = dict(b)
    last = b["edge_win"] == b["edge_win"].max()
    b2["x_num"] = b["x_num"].clone()
    b2["x_num"][last] += 3.0
    earlier = ~last
    causal = model_for(store)
    torch.testing.assert_close(causal(b)["logits"][earlier], causal(b2)["logits"][earlier])
    bidir = model_for(store, causal=False)
    assert not torch.allclose(bidir(b)["logits"][earlier], bidir(b2)["logits"][earlier])


@torch.no_grad()
def test_chunks_in_a_batch_are_independent(store):
    ds = WindowSequenceDataset(store, "val", length=4)
    model = model_for(store)
    together = model(collate([ds[0], ds[1]]))["logits"]
    alone = torch.cat([model(collate([ds[0]]))["logits"], model(collate([ds[1]]))["logits"]])
    torch.testing.assert_close(together, alone, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_nodes_are_anonymous(store):
    """Renumbering the hosts of a window must not change any prediction (no identity information)."""
    item = _chunk(store)
    rng = np.random.default_rng(0)
    perm_item = {"score_from": item["score_from"], "graphs": []}
    for g in item["graphs"]:
        perm = rng.permutation(g["n_nodes"])  # old node i becomes perm[i]
        g2 = dict(g, src=perm[g["src"]], dst=perm[g["dst"]])
        g2["node_host"] = np.empty_like(g["node_host"])
        g2["node_host"][perm] = g["node_host"]
        perm_item["graphs"].append(g2)
    model = model_for(store)
    torch.testing.assert_close(model(collate([item]))["logits"], model(collate([perm_item]))["logits"],
                               rtol=1e-4, atol=1e-5)


def test_training_script_end_to_end(store_dir, tmp_path):
    run = tmp_path / "run"
    cmd = [sys.executable, str(ROOT / "src" / "train_tgt.py"), str(store_dir), str(run), "--epochs", "2",
           "--length", "4", "--d", "32", "--n-temporal", "1", "--workers", "0", "--cpu"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
    for f in ["best.pt", "history.json", "metrics_val.json", "metrics_test.json", "preds_test.npz"]:
        assert (run / f).exists(), f
    p = np.load(run / "preds_test.npz")
    s = GraphStore(store_dir)
    np.testing.assert_array_equal(p["row"], np.sort(s.row[s.flow_index("test")]))
    np.testing.assert_allclose(p["prob"].astype(np.float32).sum(1), 1, atol=1e-2)


def test_models_run_under_autocast(store):
    """The GPU path trains with fp16 autocast; bf16 autocast on CPU exercises the same mixed-dtype code paths."""
    from baselines_nn import BiLSTMBaseline, FlowTransformer
    from cvae import ConditionalVAE
    from sequences import host_context

    m = store.meta
    b = collate([WindowSequenceDataset(store, "train", length=4)[i] for i in range(2)])
    models = [model_for(store).train(),
              BiLSTMBaseline(len(m["numeric_features"]), m["cat_cardinality"], len(m["classes"]), d=16).train(),
              FlowTransformer(len(m["numeric_features"]), m["cat_cardinality"], len(m["classes"]), d=16).train()]
    for model in models:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(b)["logits"]
        loss = F.cross_entropy(logits.float(), b["y_attack"])
        loss.backward()
        assert torch.isfinite(loss)
    vae = ConditionalVAE(len(m["numeric_features"]), 7 + 2 * len(m["numeric_features"]), m["cat_cardinality"][:2],
                         latent=4, hidden=16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _, _ = vae.loss(b["x_num"], b["x_cat"][:, :2], host_context(b))
        s, _, _ = vae.score(b["x_num"], b["x_cat"][:, :2], host_context(b))
    loss.backward()
    assert torch.isfinite(loss) and s.dtype == torch.float32 and torch.isfinite(s).all()
