"""Per-flow classical baselines: Random Forest and XGBoost on the scaled flow features (no graph, no time).

Training rows: flows of the training split, at most --per-class random flows per class so the 13.5M-flow split
fits in memory; class weights (count^-power) balance what imbalance remains. Evaluation: every flow of val and
test, in chunks. Outputs match train_tgt.py (preds_{split}.npz, metrics_{split}.json, store_meta.json), so
evaluate.py treats every classifier the same way.

Usage:
    python src/baselines.py data/graphs/cicids2018 runs/rf --model rf
    python src/baselines.py data/graphs/cicids2018 runs/xgb --model xgb
    python src/baselines.py data/graphs/cicids2018 runs/xgb_wo_brute --model xgb --holdout-family brute_force
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from graphs import GraphStore
from metrics import class_weights, classification_report
from train_tgt import holdout_classes


def features(store, idx):
    """Scaled numeric features plus the PROTOCOL / L7_PROTO codes as ordinal columns (trees split them)."""
    return np.concatenate([np.asarray(store.x_num[idx], np.float32), np.asarray(store.x_cat[idx, :2], np.float32)],
                          axis=1)


def sample_per_class(store, split, cap, rng, exclude=()):
    idx = store.flow_index(split)
    y = np.asarray(store.y_attack[idx], np.int64)
    keep = []
    for k in np.unique(y):
        if k in exclude:
            continue
        rows = np.flatnonzero(y == k)
        keep.append(rows if len(rows) <= cap else rng.choice(rows, cap, replace=False))
    keep = np.sort(np.concatenate(keep))
    return idx[keep], y[keep]


def predict_split(model, store, split, present, n_classes, chunk=500_000):
    idx = store.flow_index(split)
    probs = []
    for i in range(0, len(idx), chunk):
        p = model.predict_proba(features(store, idx[i:i + chunk]))
        full = np.zeros((len(p), n_classes), np.float32)
        full[:, present] = p
        probs.append(full.astype(np.float16))
    prob = np.concatenate(probs) if probs else np.zeros((0, n_classes), np.float16)
    return np.asarray(store.row[idx]), np.asarray(store.y_attack[idx], np.int64), prob


def main():
    ap = argparse.ArgumentParser(description="Random Forest / XGBoost per-flow baselines")
    ap.add_argument("store")
    ap.add_argument("run_dir")
    ap.add_argument("--model", choices=["rf", "xgb"], required=True)
    ap.add_argument("--per-class", type=int, default=100_000, help="max training flows per class")
    ap.add_argument("--weight-power", type=float, default=0.5)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--max-depth", type=int, default=None, help="default: unlimited (rf), 8 (xgb)")
    ap.add_argument("--holdout-family")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(a), indent=1))
    store = GraphStore(a.store)
    classes = store.classes
    held = holdout_classes(store.meta, a.holdout_family)
    (run / "store_meta.json").write_text(json.dumps(
        {k: store.meta[k] for k in ["classes", "class_family", "families", "numeric_features"]}
        | {"store": str(a.store), "held_out_classes": [classes[i] for i in held]}, indent=1))

    idx, y = sample_per_class(store, "train", a.per_class, rng, exclude=held)
    X = features(store, idx)
    present = np.unique(y)
    y_enc = np.searchsorted(present, y)  # contiguous labels 0..K-1
    sw = class_weights(np.bincount(y_enc), a.weight_power)[y_enc]
    print(f"training on {len(y):,} flows, {len(present)} classes ({time.time() - t0:.0f}s)", flush=True)

    if a.model == "rf":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=a.trees, max_depth=a.max_depth, n_jobs=-1, random_state=a.seed)
        model.fit(X, y_enc, sample_weight=sw)
    else:
        import xgboost as xgb
        vidx, vy = sample_per_class(store, "val", max(1, a.per_class // 5), rng, exclude=held)
        vmask = np.isin(vy, present)
        model = xgb.XGBClassifier(n_estimators=a.trees, max_depth=a.max_depth or 8, learning_rate=0.1,
                                  subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                                  early_stopping_rounds=20, random_state=a.seed, n_jobs=-1)
        model.fit(X, y_enc, sample_weight=sw, eval_set=[(features(store, vidx[vmask]),
                                                          np.searchsorted(present, vy[vmask]))], verbose=False)
        model.save_model(run / "model.json")
    print(f"fitted in {time.time() - t0:.0f}s", flush=True)

    for split in ["val", "test"]:
        row, yt, prob = predict_split(model, store, split, present, len(classes))
        rep = classification_report(yt, prob.argmax(1), prob.astype(np.float32), classes)
        (run / f"metrics_{split}.json").write_text(json.dumps(rep, indent=1))
        np.savez_compressed(run / f"preds_{split}.npz", row=row, y=yt, prob=prob)
        print(f"{split}: macro-F1 {rep['macro_f1']:.4f}, macro PR-AUC {rep['macro_pr_auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
