"""Train and evaluate the Temporal Graph Transformer and the neural baselines (E1; E2 ablations and E4 by flags).

Training (proposal section 5): AdamW, linear warmup then cosine decay, class-weighted cross-entropy or focal
loss, gradient clipping, early stopping on validation macro-F1, mixed precision on GPU.

Usage:
    python src/train_tgt.py data/graphs/cicids2018 runs/tgt
    python src/train_tgt.py data/graphs/cicids2018 runs/tgt_no_temporal --n-temporal 0      # E2 ablation
    python src/train_tgt.py data/graphs/cicids2018 runs/tgt_no_graph --n-graph 0            # E2 ablation
    python src/train_tgt.py data/graphs/cicids2018 runs/bilstm --model bilstm                # baseline
    python src/train_tgt.py data/graphs/cicids2018 runs/flowtf --model flow_transformer --length 1 --max-edges 2048
    python src/train_tgt.py data/graphs/cicids2018 runs/tgt_wo_brute --holdout-family brute_force   # E4 fold

--holdout-family removes every flow of that family's classes from the training and validation windows (the
classifier never sees them); the final val/test predictions use the full windows, so evaluate.py can measure
whether the VAE flags the held-out family.

Run directory: config.json, best.pt, history.json, metrics_{val,test}.json and preds_{val,test}.npz
(row = cleaned-Parquet row, y = true class, prob = class probabilities in float16), which the decision logic
(VAE + classifier) and the report read.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from graphs import GraphStore
from metrics import class_weights, classification_report
from sequences import WindowSequenceDataset, collate, to_device
from baselines_nn import BiLSTMBaseline, FlowTransformer
from tgt import TemporalGraphTransformer

MODELS = ["tgt", "bilstm", "flow_transformer"]


def weighted_loss(logits, y, weight, gamma=0.0):
    """Class-weighted cross-entropy; gamma > 0 turns it into focal loss. Normalised by the summed weights."""
    logp = F.log_softmax(logits.float(), -1)
    nll = -logp.gather(1, y[:, None]).squeeze(1)
    if gamma > 0:
        nll = (1 - torch.exp(-nll)) ** gamma * nll
    w = weight[y]
    return (w * nll).sum() / w.sum().clamp(min=1e-8)


def make_model(meta, a):
    common = {"n_num": len(meta["numeric_features"]), "cat_cardinality": meta["cat_cardinality"],
              "n_classes": len(meta["classes"]), "dropout": a.dropout, "use_port_bucket": a.port_bucket}
    kind = getattr(a, "model", "tgt")
    if kind == "bilstm":
        return BiLSTMBaseline(d=a.d, layers=a.lstm_layers, **common)
    if kind == "flow_transformer":
        return FlowTransformer(d=a.d, heads=a.heads, layers=a.flow_layers, **common)
    return TemporalGraphTransformer(d=a.d, heads=a.heads, n_graph=a.n_graph, n_temporal=a.n_temporal,
                                    max_len=max(a.length, 1), causal=not a.bidirectional, **common)


def holdout_classes(meta, family):
    """Indices of the attack classes that belong to a held-out family (E4)."""
    if not family:
        return []
    if family not in meta["families"]:
        raise ValueError(f"unknown family {family!r}; choose from {meta['families']}")
    return [i for i, f in enumerate(meta["class_family"]) if f == family and i != 0]


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    rows, ys, probs = [], [], []
    for b in loader:
        b = to_device(b, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(b)["logits"]
        m = b["scored"]
        rows.append(b["row"][m].cpu())
        ys.append(b["y_attack"][m].cpu())
        probs.append(torch.softmax(logits[m].float(), -1).half().cpu())
    order = torch.cat(rows).argsort()
    return torch.cat(rows)[order].numpy(), torch.cat(ys)[order].numpy(), torch.cat(probs)[order].numpy()


def evaluate(model, store, split, a, device, amp, classes, drop_classes=None):
    ds = WindowSequenceDataset(store, split, a.length, stride=a.eval_stride or max(1, a.length // 2),
                               drop_classes=drop_classes)
    dl = DataLoader(ds, batch_size=a.batch, collate_fn=collate, num_workers=a.workers)
    row, y, prob = predict(model, dl, device, amp)
    rep = classification_report(y, prob.argmax(1), prob.astype(np.float32), classes)
    return rep, (row, y, prob)


def main():
    ap = argparse.ArgumentParser(description="Train the Temporal Graph Transformer")
    ap.add_argument("store")
    ap.add_argument("run_dir")
    ap.add_argument("--model", choices=MODELS, default="tgt")
    ap.add_argument("--lstm-layers", type=int, default=2, help="bilstm baseline")
    ap.add_argument("--flow-layers", type=int, default=2, help="flow_transformer baseline")
    ap.add_argument("--holdout-family", help="E4: family whose classes the classifier never sees")
    ap.add_argument("--length", type=int, default=10, help="windows per chunk (L)")
    ap.add_argument("--eval-stride", type=int, default=None, help="scored windows per eval chunk (default L/2)")
    ap.add_argument("--batch", type=int, default=2, help="chunks per batch")
    ap.add_argument("--max-edges", type=int, default=None, help="subsample training windows to this many flows")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--n-graph", type=int, default=2)
    ap.add_argument("--n-temporal", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--bidirectional", action="store_true", help="temporal attention may look at later windows")
    ap.add_argument("--port-bucket", action="store_true", help="add the dst-port bucket feature (ablation)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.05, help="share of total steps used for warmup")
    ap.add_argument("--weight-power", type=float, default=0.5, help="class weight = count^-power")
    ap.add_argument("--focal-gamma", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    amp = device.type == "cuda"
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(a), indent=1))

    store = GraphStore(a.store)
    classes = store.classes
    counts = store.class_counts("train")
    held = holdout_classes(store.meta, a.holdout_family)
    counts[held] = 0  # weight 0: never a training target
    if held:
        print("held out:", [classes[i] for i in held], flush=True)
    weight = torch.tensor(class_weights(counts, a.weight_power), dtype=torch.float32, device=device)
    (run / "store_meta.json").write_text(json.dumps(
        {k: store.meta[k] for k in ["classes", "class_family", "families", "numeric_features"]}
        | {"store": str(a.store), "held_out_classes": [classes[i] for i in held]}, indent=1))
    print("train flows per class:", dict(zip(classes, counts.tolist())), flush=True)

    train = WindowSequenceDataset(store, "train", a.length, random_offset=True, max_edges=a.max_edges, seed=a.seed,
                                  drop_classes=held)
    model = make_model(store.meta, a).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}", flush=True)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1 and "emb" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim > 1 and "emb" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)
    total = a.epochs * math.ceil(len(train) / a.batch)
    warm = max(1, int(a.warmup * total))

    def lr_factor(step):  # linear warmup, then cosine decay to 5% of the peak rate
        if step < warm:
            return (step + 1) / warm
        return 0.05 + 0.475 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler(enabled=amp)

    history, best, bad = [], -1.0, 0
    for epoch in range(a.epochs):
        t0 = time.time()
        train.set_epoch(epoch)
        dl = DataLoader(train, batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=a.workers,
                        pin_memory=amp, generator=torch.Generator().manual_seed(a.seed + epoch))
        model.train()
        tot, n = 0.0, 0
        for b in dl:
            b = to_device(b, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(b)["logits"]
            loss = weighted_loss(logits, b["y_attack"], weight, a.focal_gamma)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
            n += 1
        val, _ = evaluate(model, store, "val", a, device, amp, classes, drop_classes=held)
        history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_macro_f1": val["macro_f1"],
                        "val_macro_pr_auc": val.get("macro_pr_auc"), "seconds": round(time.time() - t0, 1)})
        print(json.dumps(history[-1]), flush=True)
        if val["macro_f1"] > best:
            best, bad = val["macro_f1"], 0
            torch.save({"kind": a.model, "model": model.state_dict(), "config": vars(a), "meta": store.meta,
                        "epoch": epoch},
                       run / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop after epoch {epoch}", flush=True)
                break
        (run / "history.json").write_text(json.dumps(history, indent=1))

    (run / "history.json").write_text(json.dumps(history, indent=1))
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=False)["model"])
    for split in ["val", "test"]:
        rep, (row, y, prob) = evaluate(model, store, split, a, device, amp, classes)
        (run / f"metrics_{split}.json").write_text(json.dumps(rep, indent=1))
        np.savez_compressed(run / f"preds_{split}.npz", row=row, y=y, prob=prob)
        print(f"{split}: macro-F1 {rep['macro_f1']:.4f}, macro PR-AUC {rep.get('macro_pr_auc', float('nan')):.4f}",
              flush=True)


if __name__ == "__main__":
    main()
