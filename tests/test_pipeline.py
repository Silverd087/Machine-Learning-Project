"""VAE, baselines, decision logic, evaluation, prediction on another store (end to end on synthetic data)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from baselines_nn import BiLSTMBaseline, FlowTransformer
from conftest import synthetic_clean
from cvae import ConditionalVAE
from decision import BENIGN, KNOWN, UNKNOWN, decide, host_alerts
from graphs import GraphStore, build_store
from sequences import WindowSequenceDataset, collate, host_context

ROOT = Path(__file__).resolve().parents[1]
SMALL = ["--workers", "0", "--cpu"]


def run_script(name, *args):
    res = subprocess.run([sys.executable, str(ROOT / "src" / name), *map(str, args)], capture_output=True, text=True,
                         timeout=900)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    return res.stdout


@pytest.fixture(scope="module")
def store(store_dir):
    return GraphStore(store_dir)


@pytest.fixture(scope="module")
def runs(store_dir, tmp_path_factory):
    d = tmp_path_factory.mktemp("runs")
    run_script("train_tgt.py", store_dir, d / "tgt", "--epochs", 1, "--length", 4, "--d", 32, "--n-temporal", 1, *SMALL)
    run_script("train_tgt.py", store_dir, d / "tgt_e4", "--epochs", 1, "--length", 4, "--d", 32, "--n-temporal", 1,
               "--holdout-family", "brute_force", *SMALL)
    run_script("train_cvae.py", store_dir, d / "cvae", "--epochs", 3, "--kl-warmup", 1, "--hidden", 32,
               "--windows-per-batch", 4, *SMALL)
    return d


def test_cvae_terms():
    torch.manual_seed(0)
    m = ConditionalVAE(5, 17, [3, 4], latent=4, hidden=16).eval()
    x, xc, c = torch.randn(10, 5), torch.randint(0, 3, (10, 2)), torch.randn(10, 17)
    recon, kl = m.terms(x, xc, c, sample=False)
    assert recon.shape == kl.shape == (10,) and (kl >= 0).all() and (recon > 0).all()
    s1, _, _ = m.score(x, xc, c)
    s2, _, _ = m.score(x, xc, c)
    assert torch.equal(s1, s2)  # deterministic scoring (z = mu)
    loss, _, _ = m.train().loss(x, xc, c)
    loss.backward()


def test_cvae_run(runs, store):
    th = json.loads((runs / "cvae" / "thresholds.json").read_text())
    assert set(th) == {"fpr_0.01", "fpr_0.05"} and th["fpr_0.01"] >= th["fpr_0.05"]
    val = np.load(runs / "cvae" / "scores_val.npz")
    benign = val["score"][val["y"] == 0]
    assert abs((benign > th["fpr_0.05"]).mean() - 0.05) < 0.01  # thresholds hit their target FPR on val
    np.testing.assert_array_equal(val["row"], np.sort(store.row[store.flow_index("val")]))
    rep = json.loads((runs / "cvae" / "metrics_test.json").read_text())
    assert 0 <= rep["auroc"] <= 1


def test_decision_rules():
    prob = np.array([[0.9, 0.1, 0.0],   # confident benign, normal       -> benign
                     [0.9, 0.1, 0.0],   # confident benign, anomalous    -> benign (proposal) / unknown (override)
                     [0.1, 0.8, 0.1],   # confident attack, normal       -> known
                     [0.1, 0.8, 0.1],   # confident attack, anomalous    -> known + high anomaly
                     [0.4, 0.35, 0.25],  # unsure, anomalous             -> unknown
                     [0.4, 0.35, 0.25]])  # unsure, normal               -> benign
    score = np.array([0, 5, 0, 5, 5, 0])
    d, high, _ = decide(prob, score, tau=1.0)
    assert d.tolist() == [BENIGN, BENIGN, KNOWN, KNOWN, UNKNOWN, BENIGN]
    assert high.tolist() == [False, False, False, True, False, False]
    d, _, _ = decide(prob, score, tau=1.0, override_benign=True)
    assert d.tolist() == [BENIGN, UNKNOWN, KNOWN, KNOWN, UNKNOWN, BENIGN]
    # gated override: a very confident benign (p_top = 0.9) is trusted, not escalated by the VAE
    d, _, _ = decide(prob, score, tau=1.0, override_benign=True, p_high=0.9)
    assert d.tolist() == [BENIGN, BENIGN, KNOWN, KNOWN, UNKNOWN, BENIGN]
    # but a less-confident anomalous benign (p_top = 0.7 < 0.9) is escalated to unknown
    prob2 = prob.copy()
    prob2[1] = [0.7, 0.3, 0.0]
    d, _, _ = decide(prob2, score, tau=1.0, override_benign=True, p_high=0.9)
    assert d[1] == UNKNOWN
    # cautious: an attack call with p_top <= 0.5 is kept even when the VAE sees nothing; nothing else changes
    prob3 = np.vstack([prob2, [0.3, 0.45, 0.25], [0.3, 0.45, 0.25], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    score3 = np.append(score, [0, 5, 0, 0])
    gated, _, _ = decide(prob3, score3, tau=1.0, override_benign=True, p_high=0.9)
    cautious, _, _ = decide(prob3, score3, tau=1.0, override_benign=True, p_high=0.9, keep_unsure_attacks=True)
    assert gated.tolist() == [BENIGN, UNKNOWN, KNOWN, KNOWN, UNKNOWN, BENIGN, BENIGN, UNKNOWN, BENIGN, BENIGN]
    assert cautious.tolist() == [BENIGN, UNKNOWN, KNOWN, KNOWN, UNKNOWN, BENIGN, UNKNOWN, UNKNOWN, BENIGN, UNKNOWN]


def test_host_alerts_by_hand():
    window = np.array([0, 0, 0, 1, 1, 2])
    host = np.array([7, 7, 8, 7, 9, 9])
    flagged = np.array([1, 0, 1, 0, 1, 0], bool)
    attack = np.array([1, 0, 0, 0, 1, 0], bool)
    table, s = host_alerts(window, host, flagged, attack)
    # host-windows: (0,7) alert+attack, (0,8) alert only, (1,7) none, (1,9) alert+attack, (2,9) none
    assert table["alert"].tolist() == [True, True, False, True, False]
    assert s["alerts"] == 3 and s["true_alerts"] == 2 and s["attacking_host_windows"] == 2
    assert s["alert_precision"] == pytest.approx(2 / 3) and s["host_window_recall"] == 1.0
    assert s["false_alerts_per_hour"] == pytest.approx(1 / (3 / 60))


@pytest.mark.parametrize("model", ["rf", "xgb"])
def test_tree_baselines(store_dir, store, tmp_path, model):
    run_script("baselines.py", store_dir, tmp_path / model, "--model", model, "--trees", 20, "--per-class", 500)
    p = np.load(tmp_path / model / "preds_test.npz")
    np.testing.assert_array_equal(p["row"], store.row[store.flow_index("test")])
    assert p["prob"].shape == (len(p["row"]), len(store.classes))
    rep = json.loads((tmp_path / model / "metrics_test.json").read_text())
    assert rep["macro_f1"] > 0.5  # the synthetic attacks are easy to separate from benign traffic


def test_neural_baselines(store):
    ds = WindowSequenceDataset(store, "val", length=4)
    items = [ds[0], ds[1]]
    torch.manual_seed(0)
    for m in [BiLSTMBaseline(5, store.meta["cat_cardinality"], len(store.classes), d=16),
              FlowTransformer(5, store.meta["cat_cardinality"], len(store.classes), d=16, max_flows_per_pass=7)]:
        m.eval()
        with torch.no_grad():
            together = m(collate(items))["logits"]
            alone = torch.cat([m(collate([it]))["logits"] for it in items])
        torch.testing.assert_close(together, alone, rtol=1e-4, atol=1e-5)
        m.train()
        b = collate(items)
        torch.nn.functional.cross_entropy(m(b)["logits"], b["y_attack"]).backward()


def test_holdout_family_removes_flows(store):
    held = [store.classes.index("FTP-BruteForce"), store.classes.index("SSH-Bruteforce")]
    ds = WindowSequenceDataset(store, "train", length=4, drop_classes=held)
    for k in range(len(ds)):
        b = collate([ds[k]])
        assert not np.isin(b["y_attack"].numpy(), held).any()
        assert b["src"].numpy().max(initial=-1) < len(b["node_win"])
        assert torch.isfinite(host_context(b)).all()


def test_e4_run_and_evaluation(runs, store_dir, tmp_path):
    meta = json.loads((runs / "tgt_e4" / "store_meta.json").read_text())
    assert sorted(meta["held_out_classes"]) == ["FTP-BruteForce", "SSH-Bruteforce"]
    out = run_script("evaluate.py", store_dir, "--classifier", runs / "tgt_e4", "--vae", runs / "cvae",
                     "--out", tmp_path / "eval")
    rep = json.loads((tmp_path / "eval" / "report.json").read_text())
    r = rep["decision"]["fpr_0.01/override_benign"]
    assert r["held_out"]["flows"] > 0 and 0 <= r["held_out"]["detected"] <= 1
    assert set(rep["classifier"]["per_class"]) <= set(GraphStore(store_dir).classes)
    assert "| fpr_0.05/proposal |" in out


def test_predict_reproduces_training_outputs(runs, store_dir, tmp_path):
    run_script("predict.py", runs / "tgt" / "best.pt", store_dir, tmp_path / "p.npz", "--split", "test", "--cpu")
    a, b = np.load(tmp_path / "p.npz"), np.load(runs / "tgt" / "preds_test.npz")
    np.testing.assert_array_equal(a["row"], b["row"])
    np.testing.assert_allclose(a["prob"].astype(np.float32), b["prob"].astype(np.float32), atol=2e-3)
    run_script("predict.py", runs / "cvae" / "best.pt", store_dir, tmp_path / "s.npz", "--split", "test", "--cpu")
    a, b = np.load(tmp_path / "s.npz"), np.load(runs / "cvae" / "scores_test.npz")
    np.testing.assert_allclose(a["score"], b["score"], rtol=1e-4, atol=1e-4)


def test_cross_dataset_store_and_evaluation(runs, source, store_dir, tmp_path):
    """E3 path: an evaluation-only store with the training vocabularies, then predict + evaluate."""
    df = synthetic_clean(seed=1)
    df.loc[0, "L7_PROTO"] = 222.0  # application code never seen in the training store
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp_path / "other.parquet")
    other = GraphStore(build_store(tmp_path / "other.parquet", None, source["dir"] / "scaler.json", tmp_path / "st",
                                   reference=store_dir, batch_rows=211))
    ref = GraphStore(store_dir)
    assert (other.windows["split"] == "test").all()
    assert other.meta["vocab"] == ref.meta["vocab"] and other.meta["cat_cardinality"] == ref.meta["cat_cardinality"]
    assert other.x_cat[0, 1] == 0
    for ck, name in [(runs / "tgt" / "best.pt", "p.npz"), (runs / "cvae" / "best.pt", "s.npz")]:
        run_script("predict.py", ck, tmp_path / "st", tmp_path / name, "--cpu")
    run_script("evaluate.py", tmp_path / "st", "--classifier", runs / "tgt", "--vae", runs / "cvae",
               "--preds", tmp_path / "p.npz", "--scores", tmp_path / "s.npz", "--out", tmp_path / "eval")
    rep = json.loads((tmp_path / "eval" / "report.json").read_text())
    assert rep["flows"] == len(df) and 0 <= rep["classifier_family"]["macro_f1"] <= 1


def test_benchmark(runs, store_dir, tmp_path):
    run_script("benchmark.py", store_dir, runs / "tgt" / "best.pt", runs / "cvae" / "best.pt", "--n", 3, "--cpu",
               "--out", tmp_path / "e5.json")
    res = json.loads((tmp_path / "e5.json").read_text())
    assert [r["kind"] for r in res] == ["tgt", "cvae"]
    assert all(r["ms_per_window"] > 0 and r["peak_memory_mb"] > 0 and r["scored_flows"] > 0 for r in res)


@pytest.mark.parametrize("labelled", [True, False])
def test_app_pipeline(runs, tmp_path, labelled):
    from pipeline import analyze

    df = synthetic_clean(seed=2)
    df = df[pd_day(df) == "2018-02-15"]
    if not labelled:
        df = df.drop(columns=["Label", "Attack", "Family"])
    df.to_csv(tmp_path / "flows.csv", index=False)
    flows, alerts, summary = analyze(tmp_path / "flows.csv", runs / "tgt" / "best.pt", runs / "cvae" / "best.pt",
                                     threshold="fpr_0.05", rule="override_benign", constant_cols=[])
    assert len(flows) == summary["flows_after_cleaning"] == len(df)
    assert set(flows["decision"]) <= {"benign", "known_attack", "unknown_attack"}
    assert flows["start"].is_monotonic_increasing
    assert summary["has_labels"] == labelled and ("true_label" in flows) == labelled
    assert summary["host_alerts"] == len(alerts)
    assert summary["classifier_attacks"] == (flows["classifier_verdict"] == "attack").sum()
    assert summary["vae_anomalies"] == (flows["vae_verdict"] == "anomalous").sum()
    # full override: every anomalous flow the classifier calls benign ends as an unknown attack
    m = (flows["vae_verdict"] == "anomalous") & (flows["classifier_verdict"] == "benign")
    assert (flows.loc[m, "decision"] == "unknown_attack").all()
    if labelled:
        assert 0 <= summary["precision"] <= 1
        # the cleaned rows line up with the CSV rows they came from
        assert sorted(flows["true_label"].unique()) == sorted(df["Attack"].astype(str).unique())


def test_gate_reasons():
    """Each verdict comes with the reason that matches the branch of the rule that produced it."""
    import pandas as pd

    from pipeline import REASONS, apply_gate

    prob = np.array([[.1, .9], [.1, .9], [.45, .40], [.7, .3], [.95, .05], [.4, .45], [.95, .05]], np.float32)
    score = np.array([5, 0, 5, 5, 5, 0, 0], np.float32)
    n = len(prob)
    scored = {"flows": pd.DataFrame({"src": ["a"] * n}), "prob": prob, "score": score, "truth": None,
              "window": np.zeros(n, int), "src_host": np.zeros(n, int), "hosts": np.array(["a"]), "flows_in": n,
              "window_start": pd.to_datetime([0], unit="ms"), "classes": ["Benign", "Bot"],
              "thresholds": {"fpr_0.01": 1.0}}
    flows, _, s = apply_gate(scored, rule="gated")
    assert [REASONS.index(r) for r in flows["reason"]] == list(range(7))
    assert flows["decision"].tolist() == ["known_attack"] * 2 + ["unknown_attack"] * 2 + ["benign"] * 3
    assert s["classifier_attacks"] == 3 and s["vae_anomalies"] == 4 and "quality" not in s
    assert apply_gate(scored, rule="proposal")[0]["decision"][3] == "benign"
    assert apply_gate(scored, rule="gated", p_high=0.99)[0]["decision"][4] == "unknown_attack"
    flows, _, _ = apply_gate(scored)  # cautious by default: only the unsure attack call changes
    assert flows["decision"].tolist() == ["known_attack"] * 2 + ["unknown_attack"] * 2 + ["benign", "unknown_attack", "benign"]
    assert [REASONS.index(r) for r in flows["reason"]] == [0, 1, 2, 3, 4, 7, 6]
    with pytest.raises(ValueError):
        apply_gate(scored, rule="nope")


def test_api(runs, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    sys.path.insert(0, str(ROOT / "app"))
    import api

    client = TestClient(api.app)
    monkeypatch.setenv("NIDS_CLASSIFIER", str(tmp_path / "none.pt"))
    assert client.get("/health").json()["ready"] is False
    df = synthetic_clean(seed=5).head(300).drop(columns=["Label", "Attack", "Family"])
    assert client.post("/predict/csv", content=df.to_csv(index=False)).status_code == 503
    monkeypatch.setenv("NIDS_CLASSIFIER", str(runs / "tgt" / "best.pt"))
    monkeypatch.setenv("NIDS_VAE", str(runs / "cvae" / "best.pt"))
    assert client.get("/health").json()["ready"] is True
    r = client.post("/predict/csv", params={"rule": "gated", "threshold": "fpr_0.05"}, content=df.to_csv(index=False))
    assert r.status_code == 200, r.text
    res = r.json()["results"]
    assert len(res) == r.json()["summary"]["flows_after_cleaning"] == len(df)
    for x in res:
        assert x["classifier"]["verdict"] == ("benign" if x["classifier"]["predicted_class"] == "Benign" else "attack")
        assert x["vae"]["verdict"] in {"normal", "anomalous"}
        assert x["final"]["verdict"] in {"benign", "known_attack", "unknown_attack"} and x["final"]["reason"]
    j = client.post("/predict", json={"flows": json.loads(df.to_json(orient="records")), "threshold": "fpr_0.05"})
    assert j.status_code == 200 and j.json()["results"] == res  # JSON and CSV agree
    assert client.post("/predict", json={"flows": [{"IN_BYTES": 1}]}).status_code == 422
    assert client.post("/predict", json={"flows": []}).status_code == 422
    assert client.post("/predict/csv", content="").status_code == 422


def test_streamlit_app(runs, tmp_path):
    from streamlit.testing.v1 import AppTest

    df = synthetic_clean(seed=3)
    df[pd_day(df) == "2018-02-14"].to_csv(tmp_path / "flows.csv", index=False)
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    at.sidebar.text_input[0].set_value(str(runs / "tgt" / "best.pt"))
    at.sidebar.text_input[1].set_value(str(runs / "cvae" / "best.pt"))
    next(r for r in at.radio if r.label == "Traffic").set_value("File on this computer").run()
    next(x for x in at.text_input if x.label == "CSV path").set_value(str(tmp_path / "flows.csv")).run()
    next(x for x in at.button if x.label == "Analyze").click().run()
    assert not at.exception, at.exception
    assert {"Flows", "Known attacks", "Unknown attacks"} <= {m.label for m in at.metric}
    for rule in ["gated", "proposal", "override_benign"]:  # the gate changes without running the models again
        at.sidebar.radio[0].set_value(rule).run()
        assert not at.exception, at.exception


def test_dashboard_results(runs, store_dir, tmp_path):
    """The results page reads what the experiment scripts really write, including the E4 reports."""
    import shutil

    sys.path.insert(0, str(ROOT / "app"))
    import results

    d = tmp_path / "runs"
    shutil.copytree(runs, d)
    for clf, name in [("tgt", "tgt"), ("tgt_e4", "wo_brute_force")]:
        run_script("evaluate.py", store_dir, "--classifier", d / clf, "--vae", d / "cvae", "--out", d / "eval" / name)
    assert results.result_folders(d) == [d]
    rep = json.loads((d / "eval" / "tgt" / "report.json").read_text())
    rows = results.rule_rows(rep, "fpr_0.05").set_index("rule")
    assert list(rows.index) == ["Classifier alone", "Gate: proposal", "Gate: full override", "Gate: gated",
                                "Gate: cautious"]
    p = np.load(d / "tgt" / "preds_test.npz")
    flag, att = p["prob"].argmax(1) > 0, p["y"] > 0
    assert rows.loc["Classifier alone", "recall"] == pytest.approx((flag & att).sum() / att.sum())
    assert rows.loc["Classifier alone", "benign_fpr"] == pytest.approx(flag[~att].mean())
    e4 = results.heldout_rows(d)
    assert set(e4["family"]) == {"brute_force"} and e4["detected"].between(0, 1).all()

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(f"import sys; sys.path.insert(0, {str(ROOT / 'app')!r})\n"
                             f"import results; results.render({str(d)!r})", default_timeout=120).run()
    assert not at.exception, at.exception


def test_aggregate(tmp_path):
    import aggregate

    runs = tmp_path / "runs"
    for name, mf1 in [("tgt", 0.75), ("rf", 0.70)]:
        (runs / name).mkdir(parents=True)
        (runs / name / "metrics_test.json").write_text(json.dumps(
            {"accuracy": 0.99, "macro_f1": mf1, "binary_f1": 0.94, "macro_pr_auc": 0.82}))
    (runs / "eval" / "tgt").mkdir(parents=True)
    (runs / "eval" / "tgt" / "report.json").write_text(json.dumps({
        "classifier": {"macro_f1": 0.75}, "classifier_family": {"macro_f1": 0.88}, "vae": {"auroc": 0.77},
        "held_out_classes": [], "decision": {"fpr_0.01/gated": {
            "precision": 0.90, "recall": 0.98, "f1": 0.94, "benign_fpr": 0.01, "held_out": None,
            "hosts": {"alert_precision": 0.44, "false_alerts_per_hour": 97.0}}}}))
    (runs / "eval" / "wo_brute").mkdir(parents=True)
    (runs / "eval" / "wo_brute" / "report.json").write_text(json.dumps({
        "classifier_family": {"macro_f1": 0.8}, "vae": {"auroc": 0.77}, "held_out_classes": ["FTP-BruteForce"],
        "decision": {"fpr_0.01/gated": {
            "precision": 0.5, "recall": 0.6, "f1": 0.55, "benign_fpr": 0.02,
            "held_out": {"flows": 100, "detected": 0.42},
            "hosts": {"alert_precision": 0.1, "false_alerts_per_hour": 5.0}}}}))
    (runs / "e5_efficiency.json").write_text(json.dumps(
        [{"kind": "tgt", "parameters": 2_100_000, "ms_per_window": 10.0, "flows_per_second": 300.0,
          "peak_memory_mb": 500.0}]))
    md, out = aggregate.build(runs, runs / "e5_efficiency.json")
    assert len(out["models"]) == 2 and {m["model"] for m in out["models"]} == {"tgt", "rf"}
    assert out["evaluations"]["wo_brute"]["held_out_classes"] == ["FTP-BruteForce"]
    assert "0.4200" in md and "2,100,000" in md  # held-out detection and E5 row rendered


def pd_day(df):
    return (df["FLOW_START_MILLISECONDS"] // 60_000 * 60_000).astype("datetime64[ms]").dt.strftime("%Y-%m-%d")


def test_clean_like_training(tmp_path):
    df = synthetic_clean(seed=4).drop(columns=["Family"])
    df["FTP_COMMAND_RET_CODE"] = 0  # constant in training -> must be dropped
    df["DNS_TTL_ANSWER"] = 0        # constant only here -> must be kept (training feature)
    df = df.sample(frac=1, random_state=0)  # unsorted input
    df.to_csv(tmp_path / "raw.csv", index=False)
    rep = tmp_path / "train_report.json"
    rep.write_text(json.dumps({"constant_features_dropped": ["FTP_COMMAND_RET_CODE"]}))
    run_script("clean_like_training.py", tmp_path / "raw.csv", tmp_path / "c.parquet", tmp_path / "r.json",
               "--training-report", rep)
    out = pq.read_table(tmp_path / "c.parquet").to_pandas()
    assert "FTP_COMMAND_RET_CODE" not in out and "DNS_TTL_ANSWER" in out
    assert out["FLOW_START_MILLISECONDS"].is_monotonic_increasing and len(out) == len(df)
