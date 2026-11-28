"""Streamlit demo (proposal objective 6): upload a NetFlow CSV, get per-flow labels, anomaly scores and host alerts.

Run from the repository root:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import analyze  # noqa: E402

st.set_page_config(page_title="NetFlow intrusion detection", layout="wide")
st.title("Temporal Graph Transformer + VAE intrusion detection")
st.caption("Upload NetFlow-v3 records (NF-CSE-CIC-IDS2018-v3 schema). Each 60 s window becomes a host graph; the "
           "Graph Transformer classifies every flow and the conditional VAE scores how unlike benign traffic it is.")

with st.sidebar:
    st.header("Models")
    clf = st.text_input("Classifier checkpoint", str(ROOT / "runs" / "tgt" / "best.pt"))
    vae = st.text_input("VAE checkpoint", str(ROOT / "runs" / "cvae" / "best.pt"))
    st.header("Decision")
    threshold = st.radio("VAE threshold (benign false-positive rate)", ["fpr_0.01", "fpr_0.05"],
                         format_func=lambda k: {"fpr_0.01": "1%", "fpr_0.05": "5%"}[k])
    override = st.checkbox("Anomaly overrides a confident 'benign'", value=False,
                           help="Proposal rule: off. On: a VAE alert turns a confident benign call into "
                                "'unknown attack' (better for attack families the classifier never saw).")
    min_flows = st.number_input("Flagged flows per host and window for an alert", 1, 1000, 1)

upload = st.file_uploader("NetFlow CSV", type=["csv"])
path = st.text_input("...or a CSV path on this machine (for files over the upload limit)")
source = upload if upload is not None else (path.strip() or None)

if source is not None and st.button("Analyze", type="primary"):
    missing = [p for p in (clf, vae) if not Path(p).exists()]
    if missing:
        st.error(f"Checkpoint not found: {', '.join(missing)}")
        st.stop()
    with st.spinner("Cleaning, building window graphs, running the models..."):
        try:
            flows, alerts, summary = analyze(source, clf, vae, threshold, override, int(min_flows))
        except ValueError as e:
            st.error(str(e))
            st.stop()
    st.session_state["result"] = (flows, alerts, summary)

if "result" in st.session_state:
    flows, alerts, summary = st.session_state["result"]
    dec = summary["decisions"]
    cols = st.columns(5)
    cols[0].metric("Flows", f"{summary['flows_after_cleaning']:,}")
    cols[1].metric("Known attacks", f"{dec.get('known_attack', 0):,}")
    cols[2].metric("Unknown attacks", f"{dec.get('unknown_attack', 0):,}")
    cols[3].metric("High-anomaly known", f"{summary['high_anomaly']:,}")
    cols[4].metric("Host alerts", f"{summary['host_alerts']:,}")
    if summary["has_labels"]:
        st.info(f"Labels found in the CSV: flow precision {summary['precision']:.3f}, recall {summary['recall']:.3f}, "
                f"host-alert precision {summary['alert_precision']:.3f}")

    st.subheader("Flagged flows per minute")
    per_min = (flows.assign(minute=flows["start"].dt.floor("min"))
               .pivot_table(index="minute", columns="decision", values="src", aggfunc="count", fill_value=0))
    st.bar_chart(per_min[[c for c in ["known_attack", "unknown_attack"] if c in per_min.columns]])

    st.subheader("Host alerts")
    st.dataframe(alerts, use_container_width=True, hide_index=True)

    st.subheader("Flows")
    only = st.checkbox("Only flagged flows", value=True)
    view = flows[flows["decision"] != "benign"] if only else flows
    st.dataframe(view.head(5000), use_container_width=True, hide_index=True)
    st.caption(f"Showing {min(len(view), 5000):,} of {len(view):,} rows.")
    st.download_button("Download all flow results (CSV)", flows.to_csv(index=False).encode(), "flow_results.csv",
                       "text/csv")
    st.download_button("Download host alerts (CSV)", alerts.to_csv(index=False).encode(), "host_alerts.csv",
                       "text/csv")
