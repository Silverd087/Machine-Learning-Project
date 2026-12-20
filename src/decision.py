"""Decision logic combining the classifier and the VAE (proposal section 5), and host-level alerts.

Per flow, with p = classifier probabilities, s = VAE anomaly score, tau = VAE threshold (1% or 5% benign FPR):
  known attack    top class is an attack and max p > 0.5          (flagged high-anomaly when also s > tau)
  unknown attack  s > tau and max p < 0.5                           (the classifier is unsure)
  benign          otherwise

The proposal's rule keeps a flow benign when the classifier is confident it is benign, even if s > tau. An attack
family the classifier never saw is likely to be called benign with confidence, so E4 also reports two variants:
  override_benign=True            s > tau turns ANY "benign" top class into an unknown attack
  override_benign=True, p_high<1  s > tau escalates a benign top class to unknown ONLY when the classifier is
                                  not highly confident (p_top < p_high) -- the "gated" rule

The gated rule exists because the blunt override escalates every anomalous benign, including the ones the
classifier is (correctly) very sure about, which floods benign false positives (E1: benign FPR and host false
alerts rise sharply). Gating on classifier confidence keeps the unseen-attack recall of the override while
only overriding benigns the classifier was unsure of, so the cost in benign FPR is far smaller.

All three rules above turn an attack call with p <= 0.5 into "benign" when the VAE sees nothing unusual. In E4 that
discards most of what the classifier catches of an unseen DoS/DDoS family: it spreads its probability over several
attack classes. The "cautious" rule (now the default) fixes this:
  keep_unsure_attacks=True        an attack top class with p <= 0.5 becomes an unknown attack, whatever s is
It was added after seeing the E4 test results, so it is reported next to the original rules, not instead of them.
"""
import numpy as np

BENIGN, KNOWN, UNKNOWN = 0, 1, 2
DECISIONS = ["benign", "known_attack", "unknown_attack"]
P_HIGH_DEFAULT = 0.9  # gated rule: a benign top class with p_top >= this is trusted, never overridden by the VAE


def decide(prob, score, tau, p_min=0.5, override_benign=False, p_high=None, benign_class=0,
           keep_unsure_attacks=False):
    """Combine classifier probabilities and the VAE score into a per-flow decision.

    override_benign=False            proposal rule (a confident benign is never overridden by the VAE)
    override_benign=True, p_high=None   full override (any anomalous benign becomes unknown)
    override_benign=True, p_high<1.0    gated override (escalate a benign only when p_top < p_high)
    keep_unsure_attacks=True            also keep an attack top class with p_top <= p_min, as an unknown attack
    """
    prob = np.asarray(prob, np.float32)
    top = prob.argmax(1)
    p_top = prob.max(1)
    anomalous = np.asarray(score) > tau
    known = (top != benign_class) & (p_top > p_min)
    unknown = anomalous & (p_top < p_min)
    if override_benign:
        escalate = anomalous & (top == benign_class)
        if p_high is not None:
            escalate &= p_top < p_high  # trust a high-confidence benign, override only the uncertain ones
        unknown |= escalate
    if keep_unsure_attacks:
        unknown |= top != benign_class
    unknown &= ~known
    decision = np.where(known, KNOWN, np.where(unknown, UNKNOWN, BENIGN)).astype(np.int8)
    return decision, known & anomalous, top


def detection_report(y, decision, high_anomaly, classes=None, held_out=()):
    """Binary detection (known or unknown = attack) and, per true class, the share of each decision."""
    att = y > 0
    flag = decision != BENIGN
    tp, fp = int((flag & att).sum()), int((flag & ~att).sum())
    fn = int((~flag & att).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    name = (lambda k: classes[k]) if classes else str
    per_class = {}
    for k in np.unique(y):
        m = y == k
        per_class[name(k)] = {d: float((decision[m] == i).mean()) for i, d in enumerate(DECISIONS)}
        per_class[name(k)]["high_anomaly"] = float(high_anomaly[m].mean())
        per_class[name(k)]["flows"] = int(m.sum())
    out = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12),
           "benign_fpr": float(flag[~att].mean()) if (~att).any() else None,
           "decision_share": {d: float((decision == i).mean()) for i, d in enumerate(DECISIONS)},
           "per_class": per_class}
    if len(held_out):
        m = np.isin(y, held_out)
        out["held_out"] = {"flows": int(m.sum()),
                           "detected": float(flag[m].mean()) if m.any() else None,
                           **{d: float((decision[m] == i).mean()) if m.any() else None
                              for i, d in enumerate(DECISIONS)}}
    return out


def host_alerts(window, host, flagged, is_attack, min_flows=1):
    """Host-level alerts: a (window, source host) pair raises an alert when >= min_flows of its flows are flagged.

    An alert is correct when that host sent at least one attack flow in that window. Returns the alert table
    arrays and summary metrics (alert precision, recall over attacking host-windows, alerts per hour on
    benign traffic, i.e. false alerts per hour of evaluated traffic)."""
    key = (np.asarray(window, np.int64) << 32) | np.asarray(host, np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    n_flag = np.bincount(inv, weights=flagged.astype(np.float64), minlength=len(uk))
    n_att = np.bincount(inv, weights=is_attack.astype(np.float64), minlength=len(uk))
    alert = n_flag >= min_flows
    truth = n_att > 0
    hours = max(len(np.unique(window)) / 60.0, 1e-9)  # one window = one minute
    tp = int((alert & truth).sum())
    summary = {"alerts": int(alert.sum()), "true_alerts": tp,
               "alert_precision": tp / max(int(alert.sum()), 1),
               "attacking_host_windows": int(truth.sum()),
               "host_window_recall": tp / max(int(truth.sum()), 1),
               "false_alerts_per_hour": float((alert & ~truth).sum() / hours),
               "hours": hours}
    table = {"window": uk >> 32, "host": uk & 0xFFFFFFFF, "flagged_flows": n_flag.astype(np.int64),
             "attack_flows": n_att.astype(np.int64), "alert": alert}
    return table, summary
