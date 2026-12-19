"""Train the conditional VAE on benign training flows, set thresholds on benign validation flows, score val/test.

The VAE never sees an attack label during training (benign flows only). Model selection, however, picks the
checkpoint with the highest validation AUROC (benign vs. attack separation on the anomaly score), NOT the
lowest benign reconstruction error. Selecting on benign reconstruction optimises how well the model copies
benign traffic, which a high-capacity conditional decoder also does for attacks -- it drives benign error down
without buying separation (empirically: AUROC ~0.77, the VAE adds nothing to the decision). AUROC selection
targets the quantity the detector is actually judged on. Using the labelled validation split for *selection*
(not training) is standard practice for anomaly detectors, and the thresholds already require those labels.
Thresholds still target 1% and 5% false-positive rates on benign validation flows (proposal section 5).

Usage:
    python src/train_cvae.py data/graphs/cicids2018 runs/cvae

Run directory: config.json, best.pt, history.json, thresholds.json, metrics_{val,test}.json and
scores_{val,test}.npz (row, y, score, recon, kl) for the decision logic.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from cvae import ConditionalVAE
from graphs import GraphStore
from metrics import anomaly_report, fpr_thresholds
from sequences import WindowSequenceDataset, collate, host_context, to_device


def inputs(b):
    return b["x_num"], b["x_cat"][:, :2], host_context(b)


def window_loader(store, split, windows_per_batch, workers, shuffle=False, seed=0):
    ds = WindowSequenceDataset(store, split, length=1)
    return DataLoader(ds, batch_size=windows_per_batch, shuffle=shuffle, collate_fn=collate, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed))


def make_model(meta, a):
    n_num = len(meta["numeric_features"])
    return ConditionalVAE(n_num, 7 + 2 * n_num, meta["cat_cardinality"][:2], latent=a.latent, hidden=a.hidden,
                          dropout=a.dropout)


@torch.no_grad()
def score_split(model, store, split, device, windows_per_batch=8, workers=0, amp=False):
    model.eval()
    parts = {k: [] for k in ["row", "y", "score", "recon", "kl"]}
    for b in window_loader(store, split, windows_per_batch, workers):
        b = to_device(b, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            s, r, k = model.score(*inputs(b))
        for key, v in zip(parts, [b["row"], b["y_attack"], s, r, k]):
            parts[key].append(v.float().cpu() if v.is_floating_point() else v.cpu())
    out = {k: torch.cat(v).numpy() for k, v in parts.items()}
    order = np.argsort(out["row"], kind="stable")
    return {k: v[order] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description="Train the conditional VAE")
    ap.add_argument("store")
    ap.add_argument("run_dir")
    ap.add_argument("--latent", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--windows-per-batch", type=int, default=8)
    ap.add_argument("--max-flows", type=int, default=16384, help="benign flows used per step (random subset)")
    ap.add_argument("--kl-warmup", type=float, default=1.0, help="epochs over which beta rises from 0 to 1")
    ap.add_argument("--fpr", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    amp = device.type == "cuda"
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(a), indent=1))
    store = GraphStore(a.store)
    model = make_model(store.meta, a).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler(enabled=amp)
    gen = torch.Generator(device="cpu").manual_seed(a.seed)

    history, best, bad, step, beta = [], float("-inf"), 0, 0, 0.0
    steps_per_epoch = None
    for epoch in range(a.epochs):
        t0 = time.time()
        model.train()
        tot, n = np.zeros(3), 0
        dl = window_loader(store, "train", a.windows_per_batch, a.workers, shuffle=True, seed=a.seed + epoch)
        steps_per_epoch = steps_per_epoch or len(dl)
        for b in dl:
            benign = torch.nonzero(b["y_attack"] == 0).squeeze(1)
            if len(benign) == 0:
                continue
            if len(benign) > a.max_flows:
                benign = benign[torch.randperm(len(benign), generator=gen)[:a.max_flows]]
            b = to_device(b, device)
            x, xc, c = inputs(b)
            benign = benign.to(device)
            beta = min(1.0, step / max(1.0, a.kl_warmup * steps_per_epoch))
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss, rec, kl = model.loss(x[benign], xc[benign], c[benign], beta)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            tot += [float(loss), float(rec), float(kl)]
            n += 1
        val = score_split(model, store, "val", device, a.windows_per_batch, a.workers, amp)
        val_benign = float(val["score"][val["y"] == 0].mean())
        is_att = val["y"] > 0
        both = bool(is_att.any() and (~is_att).any())
        val_auroc = float(roc_auc_score(is_att, val["score"])) if both else float("nan")
        val_auroc_recon = float(roc_auc_score(is_att, val["recon"])) if both else float("nan")
        # select on separation (AUROC), not benign reconstruction; fall back to -benign_score if val has no attacks
        select_metric = val_auroc if val_auroc == val_auroc else -val_benign
        history.append({"epoch": epoch, "beta": beta, "train_loss": tot[0] / max(n, 1),
                        "train_recon": tot[1] / max(n, 1), "train_kl": tot[2] / max(n, 1),
                        "val_benign_score": val_benign, "val_auroc": val_auroc,
                        "val_auroc_recon_only": val_auroc_recon, "seconds": round(time.time() - t0, 1)})
        print(json.dumps(history[-1]), flush=True)
        (run / "history.json").write_text(json.dumps(history, indent=1))
        # select only once the KL term has its full weight, so scores of different epochs are comparable
        if beta < 1.0:
            continue
        if select_metric > best:
            best, bad = select_metric, 0
            torch.save({"kind": "cvae", "model": model.state_dict(), "config": vars(a), "meta": store.meta,
                        "epoch": epoch}, run / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop after epoch {epoch}", flush=True)
                break
    if not (run / "best.pt").exists():  # too few epochs to finish the KL warmup
        torch.save({"kind": "cvae", "model": model.state_dict(), "config": vars(a), "meta": store.meta,
                    "epoch": a.epochs - 1}, run / "best.pt")

    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=False)["model"])
    scores = {sp: score_split(model, store, sp, device, a.windows_per_batch, a.workers, amp) for sp in ["val", "test"]}
    thresholds = fpr_thresholds(scores["val"]["score"][scores["val"]["y"] == 0], a.fpr)
    (run / "thresholds.json").write_text(json.dumps(thresholds, indent=1))
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    ck["thresholds"] = thresholds  # the checkpoint alone is enough for the demo app
    torch.save(ck, run / "best.pt")
    for sp, s in scores.items():
        np.savez_compressed(run / f"scores_{sp}.npz", **s)
        rep = anomaly_report(s["y"], s["score"], thresholds, store.classes)
        is_att = s["y"] > 0
        if is_att.any() and (~is_att).any():  # diagnostic: does recon alone separate better than recon+KL?
            rep["auroc_recon_only"] = float(roc_auc_score(is_att, s["recon"]))
        (run / f"metrics_{sp}.json").write_text(json.dumps(rep, indent=1))
        print(f"{sp}: AUROC {rep.get('auroc', float('nan')):.4f} (recon-only "
              f"{rep.get('auroc_recon_only', float('nan')):.4f}), FPR@95%det "
              f"{rep.get('fpr_at_95_detection', float('nan')):.4f}", flush=True)


if __name__ == "__main__":
    main()
