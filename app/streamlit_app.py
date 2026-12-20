"""Dashboard: experiment results, live detection with both models and the gate, and the inference API.

Run from the repository root:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in ["src", "app"]:
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

import results  # noqa: E402
from decision import P_HIGH_DEFAULT  # noqa: E402
from network import VIEWS, window_graph  # noqa: E402
from pipeline import apply_gate, default_vae, score_flows  # noqa: E402

DEMO = ROOT / "data" / "demo" / "demo_flows.csv"
RULE_NAMES = {"cautious": "Cautious (default)", "gated": "Gated", "proposal": "Proposal", "override_benign": "Full override"}
RULE_HELP = {
    "cautious": "As gated, and an attack call with 50% confidence or less is kept as an **unknown attack** even when the "
                "VAE finds the flow normal.",
    "gated": "An attack named with over 50% confidence is a **known attack**. An anomalous flow becomes an **unknown "
             "attack** when the classifier is unsure, or calls it benign with less confidence than the limit below.",
    "proposal": "As gated, but any benign call with over 50% confidence is trusted, however anomalous the flow.",
    "override_benign": "As gated, but every anomalous flow called benign becomes an unknown attack."}
COLUMNS = {"start": "Start", "src": "From", "src_port": "Port", "dst": "To", "dst_port": "To port",
           "predicted_class": "Classifier", "p_class": "Confidence", "vae_verdict": "VAE", "anomaly_score": "Score",
           "decision": "Final verdict", "true_label": "True label"}
VERDICT = {"benign": "✅ Benign", "known_attack": "🚨 Known attack", "unknown_attack": "⚠️ Unknown attack"}

st.set_page_config(page_title="NIDS-TGT", layout="wide")
st.title("Network intrusion detection")
st.caption("A Temporal Graph Transformer names known attacks, a conditional VAE flags unusual traffic, and a gate "
           "combines them into one verdict per flow.")

with st.sidebar:
    st.header("Gate")
    rule = st.radio("Rule", list(RULE_NAMES), format_func=RULE_NAMES.get)
    st.caption(RULE_HELP[rule])
    p_high = st.slider("Trust a benign call from this confidence", 0.5, 1.0, P_HIGH_DEFAULT, 0.01,
                       disabled=rule not in ("cautious", "gated"))
    threshold = st.radio("VAE threshold", ["fpr_0.01", "fpr_0.05"], horizontal=True,
                         format_func=lambda k: f"{results.percent(k)} of benign")
    min_flows = st.number_input("Flagged flows needed for a host alert", 1, 1000, 1)
    st.header("Models")
    clf = st.text_input("Classifier checkpoint", str(ROOT / "runs" / "tgt" / "best.pt"))
    vae = st.text_input("VAE checkpoint", str(default_vae(ROOT / "runs")))


def is_attack(labels):
    return labels.astype(str).str.lower().ne("benign").map({True: "attack", False: "benign"})


def pick_window(flows, starts, flagged):
    """Window selector, opening on the window with the most flagged flows."""
    count = flagged.groupby(flows["window"]).sum()
    ids = list(count.index)
    return st.selectbox("60-second window", ids, index=ids.index(count.idxmax()),
                        format_func=lambda w: f"{starts[w]:%Y-%m-%d %H:%M}, {count[w]:,} flagged flows")


def draw(flows, window, views):
    view = st.radio("Colour links by", views, format_func=lambda v: VIEWS[v][0], horizontal=True)
    chart, shown, total = window_graph(flows[flows["window"] == window], view)
    st.altair_chart(chart, width="stretch")
    st.caption(f"Each dot is a host and each link is the traffic from one host to another; thicker means more flows. "
               f"Showing {shown:,} of {total:,} links, flagged ones first. Hover for details, scroll to zoom.")


def inspect(flows, window, summary):
    """Pick one flow and see what the classifier, the VAE and the gate said about it."""
    only = st.checkbox("Only flows where at least one model raised a flag", value=True)
    view = flows[flows["window"] == window]
    if only:
        view = view[(view["classifier_verdict"] == "attack") | (view["vae_verdict"] == "anomalous")]
    if view.empty:
        st.info("Neither model flagged a flow in this window.")
        return
    flagged_first = view["decision"].eq("benign").sort_values(kind="stable").index
    view = view.loc[flagged_first].head(2000).reset_index(drop=True)
    table = view.assign(decision=view["decision"].map(VERDICT))[[c for c in COLUMNS if c in view]]
    event = st.dataframe(table.rename(columns=COLUMNS), hide_index=True, width="stretch", height=260, on_select="rerun",
                         selection_mode="single-row")
    picked = event.selection.rows
    f = view.iloc[picked[0] if picked and picked[0] < len(view) else 0]
    cards = [("Classifier", f["predicted_class"].replace("_", " "), f"{f['p_class']:.1%} confident"),
             ("VAE", f["vae_verdict"].capitalize(), f"Score {f['anomaly_score']:.2f}, threshold {summary['tau']:.2f}"),
             ("Final verdict", VERDICT[f["decision"]], f["reason"] + ".")]
    for col, (who, what, why) in zip(st.columns(3), cards):
        with col.container(border=True):
            st.markdown(f"**{who}**")
            st.markdown(f"### {what}")
            st.write(why)
    st.caption(f"{f['src']}:{f['src_port']} to {f['dst']}:{f['dst_port']}. Select a row to inspect it.")


def show_detection(scored):
    flows, alerts, s = apply_gate(scored, threshold, rule, p_high, int(min_flows))
    dec = s["decisions"]
    cols = st.columns(5)
    cols[0].metric("Flows", f"{s['flows_after_cleaning']:,}")
    cols[1].metric("Windows", f"{s['windows']:,}")
    cols[2].metric("Known attacks", f"{dec.get('known_attack', 0):,}")
    cols[3].metric("Unknown attacks", f"{dec.get('unknown_attack', 0):,}")
    cols[4].metric("Host alerts", f"{s['host_alerts']:,}", help="One per host and 60-second window")

    st.subheader("Each model, then the gate")
    table = []
    for name, key, n in [("Classifier (Graph Transformer)", "classifier", s["classifier_attacks"]),
                         ("Anomaly detector (VAE)", "vae", s["vae_anomalies"]),
                         ("Final verdict (gate)", "final",
                          dec.get("known_attack", 0) + dec.get("unknown_attack", 0))]:
        row = {"Decision by": name, "Flows flagged": f"{n:,}"}
        if s["has_labels"]:
            q = s["quality"][key]
            row |= {"Precision": f"{q['precision']:.1%}", "Recall": f"{q['recall']:.1%}",
                    "Missed attacks": f"{q['missed_attacks']:,}", "False alarms": f"{q['false_alarms']:,}"}
        table.append(row)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    with st.expander("How the two decisions combined"):
        combos = flows.groupby(["classifier_verdict", "vae_verdict", "decision"]).size().reset_index(name="Flows")
        combos["decision"] = combos["decision"].map(VERDICT)
        st.dataframe(combos.rename(columns={"classifier_verdict": "Classifier says", "vae_verdict": "VAE says",
                                            "decision": "Final verdict"}), hide_index=True, width="stretch")

    st.subheader("Traffic graph")
    window = pick_window(flows, scored["window_start"], flows["decision"] != "benign")
    views = ["decision", "classifier_verdict", "vae_verdict"]
    if s["has_labels"]:
        flows["truth"] = is_attack(flows["true_label"])
        views.append("truth")
    draw(flows, window, views)

    st.subheader("Inspect a flow")
    inspect(flows, window, s)

    st.subheader("Host alerts")
    st.dataframe(alerts.rename(columns={"window_start": "Window", "host": "Host", "flagged_flows": "Flagged flows",
                                        "attack_flows": "True attack flows"}), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("Download flow verdicts (CSV)", flows.to_csv(index=False).encode(), "flow_results.csv")
    c2.download_button("Download host alerts (CSV)", alerts.to_csv(index=False).encode(), "host_alerts.csv")


def show_truth(raw):
    """Without the models: the traffic graph with its true labels."""
    flows = pd.DataFrame({"window": raw["FLOW_START_MILLISECONDS"] // 60_000, "src": raw["IPV4_SRC_ADDR"],
                          "dst": raw["IPV4_DST_ADDR"], "true_label": raw["Attack"].astype(str),
                          "truth": is_attack(raw["Attack"])})
    starts = {w: pd.to_datetime(w * 60_000, unit="ms") for w in flows["window"].unique()}
    draw(flows, pick_window(flows, starts, flows["truth"] == "attack"), ["truth"])


def live_tab():
    sources = (["Demo sample"] if DEMO.exists() else []) + ["Upload a CSV", "File on this computer"]
    choice = st.radio("Traffic", sources, horizontal=True)
    if choice == "Demo sample":
        source = DEMO
        st.caption("Real traffic from the test period, which the models never trained on.")
    elif choice == "Upload a CSV":
        source = st.file_uploader("NetFlow-v3 CSV", type=["csv"])
    else:
        source = st.text_input("CSV path").strip() or None
    absent = [p for p in (clf, vae) if not Path(p).exists()]
    if absent:
        st.warning("Trained models not found, so only the traffic graph with its true labels can be shown. Missing: "
                   + ", ".join(absent))
    if st.button("Show traffic" if absent else "Analyze", type="primary", disabled=source is None):
        for k in ["scored", "raw", "api_response"]:
            st.session_state.pop(k, None)
        try:
            with st.spinner("Building the window graphs and running both models..."):
                raw = pd.read_csv(source)
                raw.columns = [c.strip() for c in raw.columns]
                if not absent:
                    st.session_state["scored"] = score_flows(raw, clf, vae)
                elif "Attack" not in raw:
                    raise ValueError("it has no Attack column, so there is nothing to show without the models")
                st.session_state["raw"] = raw
        except (ValueError, KeyError, OSError) as e:
            st.error(f"Could not analyze this file: {e}")
    if "scored" in st.session_state:
        show_detection(st.session_state["scored"])
    elif "raw" in st.session_state:
        show_truth(st.session_state["raw"])


def api_tab():
    st.markdown("The API returns the classifier's decision, the VAE's decision and the gate's final verdict for every "
                "flow. Start it in a second terminal, from the repository folder:")
    st.code("python -m uvicorn app.api:app --port 8010", language="bash")
    url = st.text_input("API address", "http://127.0.0.1:8010").rstrip("/")
    st.markdown(f"Interactive documentation: {url}/docs")
    no_answer = "No answer from the API. Start it with the command above."
    if st.button("Check the API"):
        try:
            if requests.get(f"{url}/health", timeout=5).json()["ready"]:
                st.success("Running, models ready")
            else:
                st.warning("Running, but the trained models are missing")
        except (requests.RequestException, ValueError, KeyError):
            st.error(no_answer)
    if "raw" not in st.session_state:
        st.info("Load some traffic in the Live detection tab to send a window of it to the API.")
        return
    raw = st.session_state["raw"]
    win = raw["FLOW_START_MILLISECONDS"] // 60_000
    sizes = win.value_counts().sort_index()
    w = st.selectbox("Window to send", list(sizes.index), index=len(sizes) - 1,
                     format_func=lambda k: f"{pd.to_datetime(k * 60_000, unit='ms'):%Y-%m-%d %H:%M}, "
                                           f"{sizes[k]:,} flows")
    st.caption("Labels are removed before sending. The window is sent alone, without the earlier windows the "
               "classifier uses as context, so verdicts can differ slightly from the Live detection tab.")
    if st.button("Send to the API", type="primary"):
        st.session_state.pop("api_response", None)
        body = raw[win == w].drop(columns=["Label", "Attack", "Family"], errors="ignore")
        try:
            with st.spinner("Waiting for the API..."):
                r = requests.post(f"{url}/predict/csv", data=body.to_csv(index=False).encode(), timeout=600,
                                  params={"threshold": threshold, "rule": rule, "p_high": p_high},
                                  headers={"Content-Type": "text/csv"})
            if r.ok:
                st.session_state["api_response"] = r.json()
            else:
                st.error(f"The API answered {r.status_code}: {r.text[:500]}")
        except (requests.RequestException, ValueError):
            st.error(no_answer)
    if "api_response" in st.session_state:
        res = st.session_state["api_response"]["results"]
        st.dataframe(pd.DataFrame([{
            "From": x["flow"]["src"], "To": f"{x['flow']['dst']}:{x['flow']['dst_port']}",
            "Classifier": x["classifier"]["predicted_class"], "Confidence": x["classifier"]["probability"],
            "VAE": x["vae"]["verdict"], "Score": x["vae"]["anomaly_score"],
            "Final verdict": VERDICT[x["final"]["verdict"]]} for x in res]), hide_index=True, width="stretch")
        st.markdown("**Response for one flow**")
        st.json(next((x for x in res if x["final"]["verdict"] != "benign"), res[0]))


tab_results, tab_live, tab_api = st.tabs(["Experiment results", "Live detection", "Inference API"])
with tab_results:
    folders = results.result_folders(ROOT / "runs")
    if folders:
        folder = folders[0] if len(folders) == 1 else st.selectbox(
            "Results folder", folders, format_func=lambda p: p.relative_to(ROOT).as_posix())
        if len(folders) == 1:
            st.caption(f"From `{folder.relative_to(ROOT).as_posix()}`")
        results.render(folder)
    else:
        st.info("No results yet. Unzip `runs.zip` from Colab into the repository, so that "
                "`runs/tgt/metrics_test.json` exists, then reload.")
with tab_live:
    live_tab()
with tab_api:
    api_tab()
