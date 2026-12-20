"""Inference API: NetFlow records in; each model's own decision and the combined final verdict out.

Run from the repository root (local machine only by default):
    python -m uvicorn app.api:app --port 8010          then open http://127.0.0.1:8010/docs

The checkpoints are runs/tgt/best.pt and runs/cvae_l8/best.pt (else runs/cvae/best.pt), or the paths in NIDS_CLASSIFIER and NIDS_VAE.
The Graph Transformer reads a flow in the context of its 60 s window, so send whole windows, not single flows.
"""
import io
import os
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decision import P_HIGH_DEFAULT  # noqa: E402
from pipeline import RULE_DEFAULT, apply_gate, default_vae, score_flows  # noqa: E402

MAX_FLOWS = 200_000
Rule = Literal["cautious", "gated", "proposal", "override_benign"]
Threshold = Literal["fpr_0.01", "fpr_0.05"]

app = FastAPI(title="NIDS-TGT inference API", version="1.1",
              description="Temporal Graph Transformer + conditional VAE, combined by the decision gate.")


def checkpoints():
    return (Path(os.environ.get("NIDS_CLASSIFIER", ROOT / "runs" / "tgt" / "best.pt")),
            Path(os.environ.get("NIDS_VAE", default_vae(ROOT / "runs"))))


class PredictRequest(BaseModel):
    flows: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_FLOWS,
                                        description="NetFlow-v3 records (the dataset's column names)")
    threshold: Threshold = "fpr_0.01"
    rule: Rule = Field(RULE_DEFAULT, description="cautious (default): also keeps an attack call with 50% confidence "
                                                 "or less, as an unknown attack; gated, proposal, override_benign: the "
                                                 "earlier rules")
    p_high: float = Field(P_HIGH_DEFAULT, ge=0, le=1,
                          description="gated and cautious rules: a benign call at or above this probability is trusted")


def run(df, threshold, rule, p_high):
    clf, vae = checkpoints()
    missing = [str(p) for p in (clf, vae) if not p.exists()]
    if missing:
        raise HTTPException(503, f"checkpoint not found: {missing}")
    if len(df) > MAX_FLOWS:
        raise HTTPException(413, f"at most {MAX_FLOWS:,} flows per request")
    try:
        scored = score_flows(df, clf, vae, device="cuda" if torch.cuda.is_available() else "cpu")
        flows, alerts, summary = apply_gate(scored, threshold, rule, p_high)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(422, str(e)) from e
    classes, prob = scored["classes"], scored["prob"]
    top3 = np.argsort(-prob, axis=1)[:, :3]
    results = []
    for i, f in enumerate(flows.to_dict("records")):
        results.append({
            "flow": {"start": f["start"].isoformat(), "src": f["src"], "src_port": int(f["src_port"]),
                     "dst": f["dst"], "dst_port": int(f["dst_port"])},
            "classifier": {"verdict": f["classifier_verdict"], "predicted_class": f["predicted_class"],
                           "probability": round(float(f["p_class"]), 4),
                           "top3": {classes[k]: round(float(prob[i, k]), 4) for k in top3[i]}},
            "vae": {"verdict": f["vae_verdict"], "anomaly_score": round(float(f["anomaly_score"]), 4),
                    "threshold": round(summary["tau"], 4)},
            "final": {"verdict": f["decision"], "reason": f["reason"]}})
    alerts = alerts.assign(window_start=alerts["window_start"].dt.strftime("%Y-%m-%dT%H:%M:%S"))
    return {"summary": summary, "results": results, "host_alerts": alerts.to_dict("records")}


@app.get("/health")
def health():
    """Whether both checkpoints are in place."""
    clf, vae = checkpoints()
    return {"ready": clf.exists() and vae.exists(), "classifier": clf.exists(), "vae": vae.exists(),
            "device": "cuda" if torch.cuda.is_available() else "cpu"}


@app.post("/predict")
def predict(req: PredictRequest):
    """JSON records. Results are in time order; duplicate and incomplete rows are dropped (see summary)."""
    return run(pd.DataFrame(req.flows), req.threshold, req.rule, req.p_high)


@app.post("/predict/csv", openapi_extra={"requestBody": {"required": True, "content": {
    "text/csv": {"schema": {"type": "string"}}}}})
async def predict_csv(request: Request, threshold: Threshold = "fpr_0.01", rule: Rule = RULE_DEFAULT,
                      p_high: float = Query(P_HIGH_DEFAULT, ge=0, le=1)):
    """The same, with a CSV file as the request body: curl --data-binary @flows.csv -H 'Content-Type: text/csv'"""
    try:
        df = pd.read_csv(io.BytesIO(await request.body()))
    except ValueError as e:
        raise HTTPException(422, f"not a readable CSV: {e}") from e
    return await run_in_threadpool(run, df, threshold, rule, p_high)
