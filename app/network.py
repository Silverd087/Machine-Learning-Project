"""The window graph: hosts are nodes, flows are edges, coloured by what a model (or the gate) said."""
import altair as alt
import networkx as nx
import pandas as pd

GRAY, ORANGE, BLUE, INK = "#b9bec6", "#f47230", "#257de0", "#191919"
VIEWS = {  # column -> (caption, {value: (label, colour)}); normal traffic comes first and is always gray
    "decision": ("Final verdict (gate)", {"benign": ("Benign", GRAY), "known_attack": ("Known attack", ORANGE),
                                          "unknown_attack": ("Unknown attack", BLUE)}),
    "classifier_verdict": ("Classifier only", {"benign": ("Benign", GRAY), "attack": ("Attack", ORANGE)}),
    "vae_verdict": ("VAE only", {"normal": ("Normal", GRAY), "anomalous": ("Anomalous", BLUE)}),
    "truth": ("True label", {"benign": ("Benign", GRAY), "attack": ("Attack", ORANGE)}),
}


def layout(g, involved, width=10.0):
    """Position of every host: each connected group is laid out alone, then the groups are packed in rows.

    Groups with flagged traffic come first (top left). Laying groups out together would squeeze the small ones,
    often an attacker and its victim, until their link disappears under the dots."""
    groups = sorted(nx.connected_components(g), key=lambda c: (not (c & involved), -len(c), min(c)))
    pos, x, y, row = {}, 0.0, 0.0, 0.0
    for c in groups:
        sub = g.subgraph(sorted(c))
        r = 0.6 if len(c) <= 2 else 0.5 * len(c) ** 0.5
        p = nx.kamada_kawai_layout(sub) if len(c) > 2 else {h: (2 * i - 1, 0) for i, h in enumerate(sub)}
        if x > 0 and x + 2 * r > width:
            x, y, row = 0.0, y - row - 0.7, 0.0
        for h, (a, b) in p.items():
            pos[h] = (x + r + r * float(a), y - r + r * float(b))
        x, row = x + 2 * r + 0.7, max(row, 2 * r)
    return pos


def readable(candidates, pos, dx=1.1, dy=0.35):
    """The candidates, in order, whose labels would not overlap one already placed."""
    kept = []
    for h in candidates:
        if h not in kept and all(abs(pos[h][0] - pos[k][0]) > dx or abs(pos[h][1] - pos[k][1]) > dy for k in kept):
            kept.append(h)
    return kept


def window_graph(flows, view, max_links=80):
    """Chart of one window, plus (links shown, links in total). Flagged links are kept first."""
    title, values = VIEWS[view]
    names = {k: v[0] for k, v in values.items()}
    normal = next(iter(names.values()))
    detail = "true_label" if view == "truth" or "predicted_class" not in flows else "predicted_class"
    f = flows.assign(verdict=flows[view].map(names))
    links = f.groupby(["src", "dst", "verdict"], as_index=False).agg(
        flows=("verdict", "size"), detail=(detail, lambda s: ", ".join(s.value_counts().index[:3])))
    total = len(links)
    links = (links.assign(flag=links["verdict"] != normal).sort_values(["flag", "flows"], ascending=False)
             .head(max_links).reset_index(drop=True))
    g = nx.Graph()
    g.add_edges_from(links[["src", "dst"]].itertuples(index=False))
    flagged = links[links["flag"]]
    involved = set(flagged["src"]) | set(flagged["dst"])
    pos = layout(g, involved)
    for end in ["src", "dst"]:
        links[f"{end}_x"] = [float(pos[h][0]) for h in links[end]]
        links[f"{end}_y"] = [float(pos[h][1]) for h in links[end]]
    degree = pd.concat([links.groupby("src")["flows"].sum(), links.groupby("dst")["flows"].sum()])
    degree = degree.groupby(level=0).sum()
    nodes = pd.DataFrame([{"host": h, "x": float(x), "y": float(y), "flows": int(degree[h]),
                           "involved": h in involved} for h, (x, y) in pos.items()])
    named = readable([*flagged[["src", "dst"]].head(5).to_numpy().ravel(), *nodes.nlargest(5, "flows")["host"]], pos)

    def at(c):
        return alt.X(f"{c}:Q", axis=None, scale=alt.Scale(zero=False, nice=False, padding=30)) if c.endswith("x") \
            else alt.Y(f"{c}:Q", axis=None, scale=alt.Scale(zero=False, nice=False, padding=30))

    edges = alt.Chart(links.iloc[::-1]).mark_rule().encode(  # reversed: flagged links are painted last, on top
        x=at("src_x"), y=at("src_y"), x2="dst_x:Q", y2="dst_y:Q",
        color=alt.Color("verdict:N", title=title, legend=alt.Legend(orient="top", symbolStrokeWidth=4),
                        scale=alt.Scale(domain=[v[0] for v in values.values()], range=[v[1] for v in values.values()])),
        strokeWidth=alt.StrokeWidth("flows:Q", legend=None, scale=alt.Scale(type="log", range=[1.2, 7])),
        opacity=alt.condition("datum.flag", alt.value(0.95), alt.value(0.45)),
        tooltip=[alt.Tooltip("src:N", title="From"), alt.Tooltip("dst:N", title="To"),
                 alt.Tooltip("flows:Q", title="Flows", format=","), alt.Tooltip("verdict:N", title="Verdict"),
                 alt.Tooltip("detail:N", title="True class" if detail == "true_label" else "Predicted class")])
    dots = alt.Chart(nodes).mark_circle(stroke="white", strokeWidth=2, opacity=1).encode(
        x=at("x"), y=at("y"),
        size=alt.Size("flows:Q", legend=None, scale=alt.Scale(type="sqrt", range=[60, 420])),
        color=alt.condition("datum.involved", alt.value(INK), alt.value("#7b838f")),
        tooltip=[alt.Tooltip("host:N", title="Host"), alt.Tooltip("flows:Q", title="Flows", format=",")])
    words = alt.Chart(nodes[nodes["host"].isin(named)]).encode(x=at("x"), y=at("y"), text="host:N")
    chart = (edges + dots + words.mark_text(dy=-16, fontSize=12, color="white", stroke="white", strokeWidth=4)
             + words.mark_text(dy=-16, fontSize=12, color=INK))
    return chart.properties(height=560).configure_view(strokeWidth=0).interactive(), len(links), total
