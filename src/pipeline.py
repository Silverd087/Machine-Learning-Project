"""End-to-end analysis of a NetFlow CSV with trained checkpoints (used by the Streamlit app, app/streamlit_app.py).

CSV -> clean_netflow (training constant columns) -> graph store (training scaler and vocabularies, taken from the
checkpoint) -> Graph Transformer probabilities + VAE scores -> decision per flow -> host-level alerts.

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
from decision import DECISIONS, decide, host_alerts
from graphs import GraphStore, build_store, scaler_from_meta

REPO = Path(__file__).resolve().parents[1]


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


def analyze(src, classifier_ckpt, vae_ckpt, threshold="fpr_0.01", override_benign=False, min_flows=1,
            constant_cols=None, workdir=None, device="cpu"):
    """Return (flows DataFrame, host alerts DataFrame, summary dict)."""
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
    clean, rep = clean_netflow(df, constant_cols=training_constant_columns() if constant_cols is None
                               else constant_cols)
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
    tau = ck_v["thresholds"][threshold]
    prob = p["prob"].astype(np.float32)
    dec, high, top = decide(prob, s["score"], tau, override_benign=override_benign)

    idx = store.index_of_rows(p["row"])
    win, src_h, dst_h = store.hosts_of(idx)
    hosts = np.array(store.hosts())
    c = clean.iloc[p["row"]].reset_index(drop=True)
    flows = pd.DataFrame({
        "start": pd.to_datetime(c["FLOW_START_MILLISECONDS"], unit="ms"),
        "src": hosts[src_h], "src_port": c["L4_SRC_PORT"].to_numpy(), "dst": hosts[dst_h],
        "dst_port": c["L4_DST_PORT"].to_numpy(), "predicted_class": np.array(meta["classes"])[top],
        "p_class": prob.max(1), "anomaly_score": s["score"], "decision": np.array(DECISIONS)[dec],
        "high_anomaly": high})
    if has_labels:
        flows["true_label"] = c["Attack"].astype(str).to_numpy()
    flagged = dec != 0
    truth = (c["Label"].to_numpy() > 0) if has_labels else np.zeros(len(c), bool)
    table, hs = host_alerts(win, src_h, flagged, truth, min_flows)
    alerts = pd.DataFrame({"window_start": pd.to_datetime(store.window_id[table["window"]] * store.meta["window_ms"],
                                                          unit="ms"),
                           "host": hosts[table["host"]], "flagged_flows": table["flagged_flows"]})
    if has_labels:
        alerts["attack_flows"] = table["attack_flows"]
    alerts = alerts[table["alert"]].sort_values(["window_start", "flagged_flows"], ascending=[True, False])
    summary = {"flows_in": int(len(df)), "flows_after_cleaning": int(len(clean)), "windows": len(store),
               "threshold": threshold, "tau": float(tau), "override_benign": override_benign,
               "decisions": flows["decision"].value_counts().to_dict(), "high_anomaly": int(high.sum()),
               "host_alerts": int(len(alerts)), "has_labels": has_labels}
    if has_labels:
        tp, fp, fn = int((flagged & truth).sum()), int((flagged & ~truth).sum()), int((~flagged & truth).sum())
        summary.update({"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                        "alert_precision": hs["alert_precision"]})
    if tmp is not None:
        del store
        tmp.cleanup()  # on Windows files still memory-mapped are left for the OS to remove
    return flows, alerts.reset_index(drop=True), summary
