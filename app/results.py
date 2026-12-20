"""Results page: reads the metric files in a runs/ folder and draws E1-E5. Missing experiments are skipped."""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#b9bec6", "#191919"
BLUES = ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
NAMES = {"tgt": "Graph Transformer (ours)", "tgt_focal": "Graph Transformer, focal loss", "rf": "Random Forest",
         "xgb": "XGBoost", "bilstm": "BiLSTM", "flowtf": "Per-flow Transformer",
         "tgt_p30": "Graph Transformer, all 30 epochs",
         "tgt_no_graph": "Without graph attention", "tgt_no_temporal": "Without temporal attention"}
METRICS = {"macro_f1": "Macro-F1 (all classes)", "binary_f1": "Binary F1 (attack or benign)",
           "macro_pr_auc": "Macro PR-AUC", "accuracy": "Accuracy"}
RULES = {"classifier": "Classifier alone", "proposal": "Gate: proposal", "gated": "Gate: gated",
         "cautious": "Gate: cautious", "override_benign": "Gate: full override"}
DEFAULT_RULES = [RULES["cautious"]]
E1 = ["tgt", "tgt_focal", "rf", "xgb", "bilstm", "flowtf"]
E2 = ["tgt", "tgt_p30", "tgt_no_graph", "tgt_no_temporal"]


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def result_folders(runs):
    """runs/ itself and any subfolder laid out like it, e.g. an older set of results."""
    runs = Path(runs)
    folders = [runs, *sorted(p for p in runs.glob("*") if p.is_dir())]
    return [d for d in folders if any(d.glob("*/metrics_test.json"))]


def label(name):
    return NAMES.get(name, name)


def percent(threshold):
    return f"{float(threshold.split('_')[1]):.0%}"


def bars(df, x, y, title, fmt=".3f", highlight=None, height=34, sort="-x"):
    """Horizontal bars, one colour (highlighted rows blue, the rest gray), value at the end of each bar."""
    colour = alt.condition(alt.FieldOneOfPredicate(y, highlight), alt.value(BLUE), alt.value(GRAY)) if highlight \
        else alt.value(BLUE)
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=260, ticks=False, domain=False)),
        x=alt.X(f"{x}:Q", title=title, scale=alt.Scale(zero=True, domainMax=max(float(df[x].max()) * 1.25, 1e-9)),
                axis=alt.Axis(grid=False, labels=False, ticks=False, domain=False)),  # every bar is labelled
        tooltip=[alt.Tooltip(f"{y}:N", title=" "), alt.Tooltip(f"{x}:Q", title=title, format=fmt)])
    return (base.mark_bar(size=16, cornerRadiusEnd=4).encode(color=colour)
            + base.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text(f"{x}:Q", format=fmt))
            ).properties(height=height * max(len(df), 1) + 40)


def line(df, title):
    """Lines over epochs; df has columns epoch, series, value."""
    two = df["series"].nunique() > 1
    colour = alt.Color("series:N", title=None, scale=alt.Scale(range=[BLUE, ORANGE]),
                       legend=alt.Legend(orient="top") if two else None)
    return alt.Chart(df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60)).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(grid=False, tickMinStep=1)),
        y=alt.Y("value:Q", title=title, scale=alt.Scale(zero=False)), color=colour,
        tooltip=["series", "epoch", alt.Tooltip("value:Q", format=".4f")]).properties(height=300)


def detection_from_confusion(rep):
    """Precision, recall and benign FPR of the classifier alone (any attack class = flagged)."""
    c = np.array(rep["confusion"], float)
    if rep["confusion_labels"][0].lower() != "benign":
        return None
    flagged = c.sum(1) - c[:, 0]
    tp, fp, att = flagged[1:].sum(), flagged[0], c[1:].sum()
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(att, 1), "benign_fpr": fp / max(c[0].sum(), 1)}


def rule_rows(rep, threshold):
    """One row per decision rule at one VAE threshold, the classifier alone first."""
    rows = []
    alone = detection_from_confusion(rep["classifier"]) if "classifier" in rep else None
    if alone:
        rows.append({"rule": "classifier", **alone,
                     "false_alerts": rep["classifier_only_hosts"]["false_alerts_per_hour"]})
    for key, r in rep["decision"].items():
        th, rule = key.split("/")
        if th == threshold:
            rows.append({"rule": rule, **{k: r[k] for k in ["precision", "recall", "benign_fpr"]},
                         "false_alerts": r["hosts"]["false_alerts_per_hour"]})
    return pd.DataFrame(rows).assign(rule=lambda d: d["rule"].map(lambda k: RULES.get(k, k)))


def heldout_rows(root):
    """Share of the unseen family's flows caught, per held-out family and rule (E4)."""
    rows = []
    for d in sorted((root / "eval").glob("wo_*")):
        rep = load(d / "report.json")
        if not rep or not rep.get("held_out_classes"):
            continue
        fam = d.name.removeprefix("wo_")
        if "classifier" in rep and rep["classifier"]["confusion_labels"][0].lower() == "benign":
            lab, c = rep["classifier"]["confusion_labels"], np.array(rep["classifier"]["confusion"], float)
            i = [lab.index(k) for k in rep["held_out_classes"] if k in lab]
            rows.append({"family": fam, "threshold": "both", "rule": RULES["classifier"],
                         "detected": 1 - c[i, 0].sum() / max(c[i].sum(), 1),
                         "benign_fpr": detection_from_confusion(rep["classifier"])["benign_fpr"]})
        for key, r in rep["decision"].items():
            th, rule = key.split("/")
            if (r.get("held_out") or {}).get("detected") is not None:
                rows.append({"family": fam, "threshold": th, "rule": RULES.get(rule, rule),
                             "detected": r["held_out"]["detected"], "benign_fpr": r["benign_fpr"]})
    return pd.DataFrame(rows)


def comparison(root, names, metric, title):
    rows = [{"model": label(n), **{k: m.get(k) for k in METRICS}} for n in names
            if (m := load(root / n / "metrics_test.json"))]
    if len(rows) < 2:
        missing = [label(n) for n in names if not (root / n / "metrics_test.json").exists()]
        st.info(f"{title}: not available yet. Missing: {', '.join(missing)}.")
        return
    df = pd.DataFrame(rows)
    st.altair_chart(bars(df, metric, "model", METRICS[metric], highlight=[label("tgt")]), width="stretch")
    with st.expander("Table"):
        st.dataframe(df.rename(columns={"model": "Model", **METRICS}).style.format(precision=4), hide_index=True,
                     width="stretch")


def per_class(root, names):
    name = st.selectbox("Model", names, format_func=label, key="per_class_model")
    m = load(root / name / "metrics_test.json")
    left, right = st.columns([2, 3])
    df = pd.DataFrame([{"class": k, "f1": v["f1"], "precision": v["precision"], "recall": v["recall"],
                        "flows": v["support"]} for k, v in m["per_class"].items()])
    with left:
        st.markdown("**F1 per class**")
        st.altair_chart(bars(df, "f1", "class", "F1", fmt=".2f", height=26), width="stretch")
    with right:
        st.markdown("**Confusion matrix**, share of each true class")
        lab, c = m["confusion_labels"], np.array(m["confusion"], float)
        share = c / np.maximum(c.sum(1, keepdims=True), 1)
        cells = pd.DataFrame([{"true": lab[i], "predicted": lab[j], "share": share[i, j], "flows": int(c[i, j])}
                              for i in range(len(lab)) for j in range(len(lab))])
        st.altair_chart(alt.Chart(cells).mark_rect(stroke="white", strokeWidth=2).encode(
            x=alt.X("predicted:N", sort=lab, title="Predicted",
                    axis=alt.Axis(labelAngle=-45, labelLimit=160, labelOverlap=False)),
            y=alt.Y("true:N", sort=lab, title="True", axis=alt.Axis(labelLimit=180, labelOverlap=False)),
            color=alt.Color("share:Q", title="Share", scale=alt.Scale(domain=[0, 1], range=BLUES),
                            legend=alt.Legend(format=".0%")),
            tooltip=["true", "predicted", alt.Tooltip("share:Q", format=".1%"), alt.Tooltip("flows:Q", format=",")]
        ).properties(height=480), width="stretch")
    with st.expander("Table"):
        st.dataframe(df.style.format({"f1": "{:.3f}", "precision": "{:.3f}", "recall": "{:.3f}", "flows": "{:,}"}),
                     hide_index=True, width="stretch")


def vae_section(root):
    found = [d.name for d in sorted(root.glob("cvae*")) if (d / "metrics_test.json").exists()]
    if not found:
        st.info("VAE results: not available yet.")
        return
    name = st.selectbox("VAE", found, key="vae_run")
    test, val = load(root / name / "metrics_test.json"), load(root / name / "metrics_val.json") or {}
    hist = pd.DataFrame(load(root / name / "history.json") or [])
    if "val_auroc" not in hist:
        st.warning("These results come from the VAE trained before the checkpoint-selection fix.")
    cols = st.columns(4)
    cols[0].metric("Validation AUROC", f"{val.get('auroc', float('nan')):.3f}")
    cols[1].metric("Test AUROC", f"{test.get('auroc', float('nan')):.3f}", help="0.5 is chance, 1.0 is perfect")
    cols[2].metric("Benign flagged to catch 95% of attacks", f"{test.get('fpr_at_95_detection', float('nan')):.1%}")
    cols[3].metric("Attacks flagged at the 1% threshold", f"{test['thresholds']['fpr_0.01']['attack_detection']:.1%}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Share of each class the VAE flags**")
        th = st.radio("Threshold (benign flows flagged on validation)", list(test["thresholds"]), horizontal=True,
                      format_func=percent, key="vae_threshold")
        share = pd.DataFrame(test["thresholds"][th]["flagged_share_per_class"].items(), columns=["class", "share"])
        st.altair_chart(bars(share, "share", "class", "Flows flagged", fmt=".1%", height=26), width="stretch")
    with right:
        if "val_auroc" in hist:
            st.markdown("**Validation AUROC during training**")
            names = {"val_auroc": "Full score", "val_auroc_recon_only": "Reconstruction only"}
            long = hist.melt("epoch", list(names), "series", "value").replace({"series": names})
            st.altair_chart(line(long, "AUROC"), width="stretch")
        elif len(hist):
            st.markdown("**Mean score of benign validation flows during training**")
            long = hist[["epoch"]].assign(series="Benign score", value=hist["val_benign_score"])
            st.altair_chart(line(long, "Score"), width="stretch")


def gate_section(root):
    evals = [d.name for d in sorted((root / "eval").glob("*")) if (d / "report.json").exists()
             and not d.name.startswith("wo_")]
    if not evals:
        st.info("Gate results: not available yet.")
        return
    c1, c2 = st.columns(2)
    name = c1.selectbox("Classifier", evals, index=evals.index("tgt") if "tgt" in evals else 0, format_func=label)
    th = c2.radio("VAE threshold", ["fpr_0.01", "fpr_0.05"], horizontal=True, key="gate_threshold",
                  format_func=percent)
    df = rule_rows(load(root / "eval" / name / "report.json"), th)
    order = [v for v in RULES.values() if v in set(df["rule"])]
    panels = [("recall", "Attacks caught (recall)", ".2%"), ("precision", "Flags that are attacks (precision)", ".1%"),
              ("benign_fpr", "Benign flows flagged", ".2%"), ("false_alerts", "False host alerts per hour", ",.0f")]
    for row in (panels[:2], panels[2:]):
        for col, (k, title, fmt) in zip(st.columns(2), row):
            col.altair_chart(bars(df, k, "rule", title, fmt=fmt, sort=order, highlight=DEFAULT_RULES),
                             width="stretch")
    with st.expander("Table"):
        st.dataframe(df, hide_index=True, width="stretch")


def heldout_section(root):
    df = heldout_rows(root)
    if df.empty:
        st.info("Held-out families (E4): not available yet.")
        return
    th = st.radio("VAE threshold", ["fpr_0.01", "fpr_0.05"], horizontal=True, key="e4_threshold", format_func=percent)
    df = df[df["threshold"].isin([th, "both"])]
    order = [v for v in RULES.values() if v in set(df["rule"])]
    groups = list(df.groupby("family"))
    for i in range(0, len(groups), 2):
        for col, (fam, g) in zip(st.columns(2), groups[i:i + 2]):
            col.markdown(f"**{fam.replace('_', ' ')}**")
            col.altair_chart(bars(g, "detected", "rule", "Unseen attack flows caught", fmt=".1%", sort=order,
                                  highlight=DEFAULT_RULES), width="stretch")
    with st.expander("Table"):
        st.dataframe(df, hide_index=True, width="stretch")


def efficiency_section(root):
    eff = load(root / "e5_efficiency.json")
    if not eff:
        st.info("Efficiency (E5): not available yet.")
        return
    names = {"cvae": "Conditional VAE", "flow_transformer": label("flowtf"), "tgt": label("tgt"), "bilstm": "BiLSTM"}
    df = pd.DataFrame(eff).assign(model=lambda d: d["kind"].map(lambda k: names.get(k, k)))
    for col, (k, title, fmt) in zip(st.columns(3), [("ms_per_window", "ms per 60 s window", ",.1f"),
                                                    ("flows_per_second", "Flows per second", ",.0f"),
                                                    ("peak_memory_mb", "Peak memory (MB)", ",.0f")]):
        col.altair_chart(bars(df, k, "model", title, fmt=fmt), width="stretch")
    st.caption(f"Measured on {', '.join(sorted(set(df['device'])))}.")


def render(root):
    root = Path(root)
    tgt, rep = load(root / "tgt" / "metrics_test.json"), load(root / "eval" / "tgt" / "report.json")
    if tgt:
        cols = st.columns(4)
        cols[0].metric("Macro-F1, all classes", f"{tgt['macro_f1']:.3f}")
        cols[1].metric("Attack or benign, F1", f"{tgt['binary_f1']:.3f}")
        if rep:
            cols[2].metric("Attack family, macro-F1", f"{rep['classifier_family']['macro_f1']:.3f}")
            cols[3].metric("Test flows", f"{rep['flows']:,}")
        st.caption("Graph Transformer on the held-out test period.")

    st.header("Model comparison")
    metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    left, right = st.columns(2)
    with left:
        st.subheader("Against the baselines (E1)")
        comparison(root, E1, metric, "Baselines")
    with right:
        st.subheader("What each part adds (E2)")
        comparison(root, E2, metric, "Ablations")

    st.header("Results per attack class")
    names = [n for n in NAMES if (root / n / "metrics_test.json").exists()]
    if names:
        per_class(root, names)
    st.header("Anomaly detector (VAE)")
    vae_section(root)
    st.header("The gate: classifier and VAE combined")
    gate_section(root)
    st.header("Attack families never seen in training (E4)")
    heldout_section(root)
    st.header("Efficiency (E5)")
    efficiency_section(root)
