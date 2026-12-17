"""Run a trained classifier (train_tgt.py) or VAE (train_cvae.py) checkpoint on any store and split.

Used for cross-dataset transfer (E3: train on NF-CSE-CIC-IDS2018-v3, test on NF-UNSW-NB15-v3) and by the
Streamlit app. The store must have the same model inputs as the training store: build it with the training
scaler and `--reference <training store>` (graphs.py), after cleaning with the training constant columns.

Usage:
    python src/predict.py runs/tgt/best.pt data/graphs/unsw runs/unsw/preds_test.npz --split test
    python src/predict.py runs/cvae/best.pt data/graphs/unsw runs/unsw/scores_test.npz --split test
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import train_cvae
import train_tgt
from graphs import GraphStore
from sequences import WindowSequenceDataset, collate


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = argparse.Namespace(**ck["config"])
    kind = ck.get("kind", "tgt")
    model = (train_cvae.make_model if kind == "cvae" else train_tgt.make_model)(ck["meta"], a)
    model.load_state_dict(ck["model"])
    return kind, model.to(device).eval(), a, ck["meta"]


def check_inputs(train_meta, store):
    for k in ["numeric_features", "cat_cardinality"]:
        if train_meta[k] != store.meta[k]:
            raise ValueError(f"store {store.root} has different {k} than the training store; rebuild it with the "
                             "training scaler and --reference")


def run(ckpt, store, split="test", device="cpu", batch=2, workers=0):
    """Return ('cvae', scores dict) or (kind, preds dict) for every flow of `split`."""
    device = torch.device(device)
    kind, model, a, meta = load_checkpoint(ckpt, device)
    check_inputs(meta, store)
    if kind == "cvae":
        return kind, train_cvae.score_split(model, store, split, device, a.windows_per_batch, workers)
    ds = WindowSequenceDataset(store, split, a.length, stride=a.eval_stride or max(1, a.length // 2))
    dl = DataLoader(ds, batch_size=batch, collate_fn=collate, num_workers=workers)
    row, y, prob = train_tgt.predict(model, dl, device, amp=False)
    return kind, {"row": row, "y": y, "prob": prob}


def main():
    ap = argparse.ArgumentParser(description="Predict with a trained checkpoint")
    ap.add_argument("checkpoint")
    ap.add_argument("store")
    ap.add_argument("out_npz")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    kind, out = run(a.checkpoint, GraphStore(a.store), a.split, device, a.batch, a.workers)
    Path(a.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out_npz, **out)
    print(f"{kind}: {len(out['row']):,} flows -> {a.out_npz}")


if __name__ == "__main__":
    main()
