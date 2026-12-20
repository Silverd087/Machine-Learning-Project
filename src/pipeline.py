"""End-to-end analysis of NetFlow records with trained checkpoints (used by app/streamlit_app.py and app/api.py).

CSV -> clean_netflow (training constant columns) -> graph store (training scaler and vocabularies, taken from the
checkpoint) -> Graph Transformer probabilities + VAE scores -> decision per flow -> host-level alerts.

Two steps, so the decision settings can change without running the models again:
  score_flows()  runs both models and returns their raw outputs
  apply_gate()   turns those outputs into the classifier verdict, the VAE verdict and the combined final verdict

The CSV needs the NetFlow-v3 columns used in training. Label / Attack columns are optional: when present the
result also carries the true labels so the app can show detection metrics.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import predict
from cleaning import clean_netflow
from decision import DECISIONS, P_HIGH_DEFAULT, decide, host_alerts
from graphs import GraphStore, build_store, scaler_from_meta

REPO = Path(__file__).resolve().parents[1]
P_MIN = 0.5
RULES = {"proposal": {"override_benign": False}, "override_benign": {"override_benign": True},
         "gated": {"override_benign": True, "p_high": P_HIGH_DEFAULT},
         "cautious": {"override_benign": True, "p_high": P_HIGH_DEFAULT, "keep_unsure_attacks": True}}
RULE_DEFAULT = "cautious"


def default_vae(runs):
    """Checkpoint of the 8-number VAE (best validation AUROC) if present, else the 16-number one."""
    small = Path(runs) / "cvae_l8" / "best.pt"
    return small if small.exists() else Path(runs) / "cvae" / "best.pt"



def training_constant_columns(report=REPO / "reports" / "cleaning_report.json"):
    return json.loads(Path(report).read_text())["constant_features_dropped"]


def load_raw(src):
    df = pd.read_csv(src) if not isinstance(src, pd.DataFrame) else src.copy()
    df.columns = [c.strip() for c in df.columns]
    has_labels = "Attack" in df.columns
    if not has_labels:
        df["Attack"] = "Benign"  # placeholder so the cleaning code runs; not used as ground truth
        df["Label"] = 0
    elif "Label" not in df.columns:
        df["Label"] = (df["Attack"].astype(str).str.lower() != "benign").astype("int8")
    for c in ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"]:
        if c in df.columns:
            df[c] = df[c].astype(str).astype("category")
    return df, has_labels


def score_flows(src, classifier_ckpt, vae_ckpt, constant_cols=None, workdir=None, device="cpu"):
    """Run both models on raw NetFlow records (CSV path, file object or DataFrame); no decision is taken here."""
    ck_c = torch.load(classifier_ckpt, map_location="cpu", weights_only=False)
    ck_v = torch.load(vae_ckpt, map_location="cpu", weights_only=False)
    if "thresholds" not in ck_v:
        raise ValueError("VAE checkpoint has no thresholds; retrain with the current train_cvae.py")
    meta = ck_c["meta"]
    df, has_labels = load_raw(src)
    need = meta["numeric_features"] + ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR",
                                       "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns used by the model: {missing}")
    clean, _ = clean_netflow(df, constant_cols=training_constant_columns() if constant_cols is None
                             else constant_cols)
    if len(clean) == 0:
        raise ValueError("no usable flows: every row has missing values")
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if workdir is None else None
    wd = Path(workdir or tmp.name)
    wd.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(clean, preserve_index=False), wd / "clean.parquet")
    (wd / "ref").mkdir(exist_ok=True)
    (wd / "ref" / "meta.json").write_text(json.dumps(meta))
    store = GraphStore(build_store(wd / "clean.parquet", None, scaler_from_meta(meta), wd / "store",
                                   reference=wd / "ref", split_all="test"))
    _, p = predict.run(classifier_ckpt, store, "test", device)
    _, s = predict.run(vae_ckpt, store, "test", device)

    win, src_h, _ = store.hosts_of(store.index_of_rows(p["row"]))
    c = clean.iloc[p["row"]].reset_index(drop=True)
    flows = pd.DataFrame({
        "start": pd.to_datetime(c["FLOW_START_MILLISECONDS"], unit="ms"),
        "src": c["IPV4_SRC_ADDR"].astype(str).to_numpy(), "src_port": c["L4_SRC_PORT"].to_numpy(),
        "dst": c["IPV4_DST_ADDR"].astype(str).to_numpy(), "dst_port": c["L4_DST_PORT"].to_numpy()})
    if has_labels:
        flows["true_label"] = c["Attack"].astype(str).to_numpy()
    out = {"flows": flows, "prob": p["prob"].astype(np.float32), "score": np.asarray(s["score"], np.float32),
           "window": win, "src_host": src_h, "hosts": np.array(store.hosts()),
           "window_start": pd.to_datetime(store.window_id * store.meta["window_ms"], unit="ms"),
           "classes": list(meta["classes"]), "thresholds": ck_v["thresholds"], "flows_in": int(len(df)),
           "truth": (c["Label"].to_numpy() > 0) if has_labels else None}
    if tmp is not None:
        del store
        tmp.cleanup()  # on Windows files still memory-mapped are left for the OS to remove
    return out


REASONS = [
    "Classifier names an attack with more than 50% confidence; the VAE also finds the flow anomalous",
    "Classifier names an attack with more than 50% confidence; the VAE finds the flow normal",
    "Classifier is unsure and the VAE finds the flow anomalous",
    "Classifier leans benign but is not confident enough, and the VAE finds the flow anomalous",
    "VAE finds the flow anomalous, but the classifier's benign call is trusted",
    "Classifier is unsure and the VAE finds the flow normal",
    "Both models find the flow benign",
    "Classifier suspects an attack but is not sure which one; the VAE finds the flow normal",
]


def explain(top, p_top, anomalous, decision):
    """Index into REASONS: why the gate gave each flow its final verdict."""
    known, unknown = decision == 1, decision == 2
    return np.select(
        [known & anomalous, known, unknown & ~anomalous, unknown & (p_top <= P_MIN), unknown, (top == 0) & anomalous,
         (top != 0) | (p_top < P_MIN)], [0, 1, 7, 2, 3, 4, 5], 6)


def apply_gate(scored, threshold="fpr_0.01", rule=RULE_DEFAULT, p_high=None, min_flows=1):
    """Combine the raw model outputs. Returns (flows DataFrame, host alerts DataFrame, summary dict).

    Per flow: classifier_verdict (its top class alone), vae_verdict (score against the threshold alone) and
    decision, the final verdict of the rule in decision.py. p_high applies to the gated and cautious rules."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {list(RULES)}")
    if threshold not in scored["thresholds"]:
        raise ValueError(f"unknown threshold {threshold!r}; choose from {list(scored['thresholds'])}")
    kw = dict(RULES[rule])
    if "p_high" in kw and p_high is not None:
        kw["p_high"] = p_high
    tau, prob, score = scored["thresholds"][threshold], scored["prob"], scored["score"]
    dec, high, top = decide(prob, score, tau, p_min=P_MIN, **kw)
    p_top, anomalous = prob.max(1), score > tau
    flows = scored["flows"].assign(
        predicted_class=np.array(scored["classes"])[top], p_class=p_top,
        classifier_verdict=np.where(top != 0, "attack", "benign"),
        anomaly_score=score, vae_verdict=np.where(anomalous, "anomalous", "normal"),
        decision=np.array(DECISIONS)[dec], high_anomaly=high,
        reason=np.array(REASONS)[explain(top, p_top, anomalous, dec)], window=scored["window"])

    flagged, has_labels = dec != 0, scored["truth"] is not None
    truth = scored["truth"] if has_labels else np.zeros(len(flows), bool)
    table, hs = host_alerts(scored["window"], scored["src_host"], flagged, truth, min_flows)
    alerts = pd.DataFrame({"window_start": scored["window_start"][table["window"]],
                           "host": scored["hosts"][table["host"]], "flagged_flows": table["flagged_flows"]})
    if has_labels:
        alerts["attack_flows"] = table["attack_flows"]
    alerts = alerts[table["alert"]].sort_values(["window_start", "flagged_flows"], ascending=[True, False])
    summary = {"flows_in": scored["flows_in"], "flows_after_cleaning": len(flows),
               "windows": len(scored["window_start"]), "threshold": threshold, "tau": float(tau), "rule": rule,
               "p_high": kw.get("p_high"), "decisions": flows["decision"].value_counts().to_dict(),
               "classifier_attacks": int((top != 0).sum()), "vae_anomalies": int(anomalous.sum()),
               "high_anomaly": int(high.sum()), "host_alerts": int(len(alerts)), "has_labels": has_labels}
    if has_labels:
        def quality(flag):
            tp, fp, fn = int((flag & truth).sum()), int((flag & ~truth).sum()), int((~flag & truth).sum())
            return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "missed_attacks": fn,
                    "false_alarms": fp}
        summary["quality"] = {"classifier": quality(top != 0), "vae": quality(anomalous), "final": quality(flagged)}
        summary.update({k: summary["quality"]["final"][k] for k in ["precision", "recall"]})
        summary["alert_precision"] = hs["alert_precision"]
    return flows, alerts.reset_index(drop=True), summary


def analyze(src, classifier_ckpt, vae_ckpt, threshold="fpr_0.01", rule=RULE_DEFAULT, p_high=None, min_flows=1,
            constant_cols=None, workdir=None, device="cpu"):
    """score_flows() then apply_gate()."""
    scored = score_flows(src, classifier_ckpt, vae_ckpt, constant_cols, workdir, device)
    return apply_gate(scored, threshold, rule, p_high, min_flows)
