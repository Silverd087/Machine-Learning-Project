"""Evaluate a classifier + VAE pair on one split: classification, family-level and binary results, the decision
logic at each VAE threshold, held-out families (E4), and host-level alerts.

Inputs are the run directories written by train_tgt.py / baselines.py (preds_{split}.npz, store_meta.json) and
train_cvae.py (scores_{split}.npz, thresholds.json), or prediction files written by predict.py for another
store (cross-dataset, E3).

Usage:
    python src/evaluate.py data/graphs/cicids2018 --classifier runs/tgt --vae runs/cvae --out runs/eval_tgt
    python src/evaluate.py data/graphs/unsw --classifier runs/tgt --vae runs/cvae \
        --preds runs/unsw/preds_test.npz --scores runs/unsw/scores_test.npz --out runs/eval_unsw     # E3
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from decision import DECISIONS, P_HIGH_DEFAULT, decide, detection_report, host_alerts
from graphs import GraphStore
from metrics import anomaly_report, classification_report


def family_report(true_fam, pred_fam):
    labels = sorted(set(true_fam.tolist()))
    return {"macro_f1": float(f1_score(true_fam, pred_fam, labels=labels, average="macro", zero_division=0)),
            "per_family_f1": dict(zip(labels, f1_score(true_fam, pred_fam, labels=labels, average=None,
                                                       zero_division=0).astype(float).tolist()))}


def evaluate(store, preds, scores, thresholds, clf_meta, min_flows=1, p_high=P_HIGH_DEFAULT):
    row, y, prob = preds["row"], preds["y"].astype(np.int64), preds["prob"].astype(np.float32)
    if not np.array_equal(row, scores["row"]):
        raise ValueError("classifier predictions and VAE scores cover different flows")
    idx = store.index_of_rows(row)
    if not np.array_equal(np.asarray(store.row[idx]), row):
        raise ValueError("predictions do not belong to this store")
    score = scores["score"]
    top = prob.argmax(1)
    same_classes = clf_meta["classes"] == store.classes
    held = [store.classes.index(c) for c in clf_meta.get("held_out_classes", []) if c in store.classes]

    rep = {"flows": int(len(row)), "same_class_space": same_classes, "held_out_classes": clf_meta.get(
        "held_out_classes", [])}
    if same_classes:
        rep["classifier"] = classification_report(y, top, prob, store.classes)
    true_fam = np.array(store.families)[np.asarray(store.y_family[idx], np.int64)]
    pred_fam = np.array(clf_meta["class_family"])[top]
    rep["classifier_family"] = family_report(true_fam, pred_fam)
    rep["classifier_binary_f1"] = float(f1_score(y > 0, top > 0, zero_division=0))
    rep["vae"] = anomaly_report(y, score, thresholds, store.classes)

    win, src_host, _ = store.hosts_of(idx)
    rep["decision"] = {}
    rules = [("proposal", {}), ("override_benign", {"override_benign": True}),
             ("gated", {"override_benign": True, "p_high": p_high}),
             ("cautious", {"override_benign": True, "p_high": p_high, "keep_unsure_attacks": True})]
    for key, tau in thresholds.items():
        for mode, kw in rules:
            d, high, _ = decide(prob, score, tau, **kw)
            r = detection_report(y, d, high, store.classes, held)
            _, r["hosts"] = host_alerts(win, src_host, d != 0, y > 0, min_flows)
            rep["decision"][f"{key}/{mode}"] = r
    _, rep["classifier_only_hosts"] = host_alerts(win, src_host, top != 0, y > 0, min_flows)
    return rep


def summary_markdown(rep):
    lines = [f"Flows: {rep['flows']:,}", ""]
    if "classifier" in rep:
        c = rep["classifier"]
        lines += [f"Classifier: macro-F1 {c['macro_f1']:.4f}, macro PR-AUC {c.get('macro_pr_auc', float('nan')):.4f}, "
                  f"binary F1 {c['binary_f1']:.4f}"]
    lines += [f"Classifier, family level: macro-F1 {rep['classifier_family']['macro_f1']:.4f}; "
              f"binary F1 {rep['classifier_binary_f1']:.4f}",
              f"VAE: AUROC {rep['vae'].get('auroc', float('nan')):.4f}, "
              f"FPR at 95% detection {rep['vae'].get('fpr_at_95_detection', float('nan')):.4f}", "",
              "| threshold / rule | precision | recall | F1 | benign FPR | " + " | ".join(DECISIONS)
              + " | held-out detected | host alert precision | false alerts/h |",
              "|---" * (8 + len(DECISIONS)) + "|"]
    for k, r in rep["decision"].items():
        shares = " | ".join(f"{r['decision_share'][d]:.4f}" for d in DECISIONS)
        held = r.get("held_out", {}).get("detected")
        lines.append(f"| {k} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['benign_fpr']:.4f} | "
                     f"{shares} | {'-' if held is None else f'{held:.4f}'} | {r['hosts']['alert_precision']:.4f} | "
                     f"{r['hosts']['false_alerts_per_hour']:.1f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Evaluate classifier + VAE decisions on one split")
    ap.add_argument("store")
    ap.add_argument("--classifier", required=True, help="classifier run directory")
    ap.add_argument("--vae", required=True, help="VAE run directory (thresholds.json)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", help="classifier predictions (default: <classifier>/preds_<split>.npz)")
    ap.add_argument("--scores", help="VAE scores (default: <vae>/scores_<split>.npz)")
    ap.add_argument("--min-flows", type=int, default=1, help="flagged flows needed for a host alert")
    ap.add_argument("--p-high", type=float, default=P_HIGH_DEFAULT,
                    help="gated and cautious rules: trust a benign top class with p_top >= this (never VAE-overridden)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    clf, vae = Path(a.classifier), Path(a.vae)
    store = GraphStore(a.store)
    preds = np.load(a.preds or clf / f"preds_{a.split}.npz")
    scores = np.load(a.scores or vae / f"scores_{a.split}.npz")
    thresholds = json.loads((vae / "thresholds.json").read_text())
    clf_meta = json.loads((clf / "store_meta.json").read_text())
    rep = evaluate(store, preds, scores, thresholds, clf_meta, a.min_flows, a.p_high)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    md = summary_markdown(rep)
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
