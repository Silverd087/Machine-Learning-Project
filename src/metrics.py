"""Evaluation metrics shared by every model (proposal section 7)."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support


def classification_report(y_true, y_pred, prob=None, classes=None):
    """Macro F1 over the classes present in y_true, per-class P/R/F1, confusion matrix, macro PR-AUC."""
    labels = np.unique(y_true)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    name = (lambda k: classes[k]) if classes else str
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "binary_f1": float(f1_score(y_true > 0, y_pred > 0, zero_division=0)),
        "per_class": {name(k): {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                "support": int(s[i])} for i, k in enumerate(labels)},
        "confusion_labels": [name(k) for k in labels],
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if prob is not None:
        ap = [average_precision_score(y_true == k, prob[:, k]) for k in labels]
        out["macro_pr_auc"] = float(np.mean(ap))
        out["per_class_pr_auc"] = {name(k): float(a) for k, a in zip(labels, ap)}
    return out


def class_weights(counts, power=0.5):
    """Inverse-frequency weights (counts^-power), normalised to mean 1 over the classes that occur."""
    counts = np.asarray(counts, dtype=np.float64)
    w = np.where(counts > 0, np.maximum(counts, 1) ** -power, 0.0)
    return w / w[counts > 0].mean()


def anomaly_report(y, score, thresholds, classes=None):
    """Anomaly detection (benign = class 0): AUROC, FPR at 95% detection, and at each threshold the benign
    false-positive rate, the attack detection rate and the flagged share of every class."""
    from sklearn.metrics import roc_auc_score, roc_curve

    is_att = y > 0
    out = {}
    if is_att.any() and (~is_att).any():
        out["auroc"] = float(roc_auc_score(is_att, score))
        fpr, tpr, _ = roc_curve(is_att, score)
        out["fpr_at_95_detection"] = float(fpr[min(np.searchsorted(tpr, 0.95), len(fpr) - 1)])
    name = (lambda k: classes[k]) if classes else str
    out["thresholds"] = {}
    for key, tau in thresholds.items():
        flag = score > tau
        out["thresholds"][key] = {
            "tau": float(tau),
            "benign_fpr": float(flag[~is_att].mean()) if (~is_att).any() else None,
            "attack_detection": float(flag[is_att].mean()) if is_att.any() else None,
            "flagged_share_per_class": {name(k): float(flag[y == k].mean()) for k in np.unique(y)},
        }
    return out


def fpr_thresholds(benign_scores, fprs=(0.01, 0.05)):
    """Score thresholds that flag the given share of benign (validation) flows."""
    return {f"fpr_{f:g}": float(np.quantile(benign_scores, 1 - f)) for f in fprs}
