import json

import numpy as np
import pytest
import torch

from graphs import GraphStore, build_store
from sequences import WindowSequenceDataset, collate, host_context, make_chunks, subsample_window
from splits import WINDOW_MS


@pytest.fixture(scope="module")
def store(store_dir):
    return GraphStore(store_dir)


def test_every_flow_is_stored_once_in_order(store, source):
    assert store.meta["n_flows"] == len(source["df"])
    np.testing.assert_array_equal(store.row, np.arange(len(source["df"])))


def test_edges_point_to_the_right_hosts(store, source):
    df, hosts = source["df"], json.loads((store.root / "hosts.json").read_text())
    hosts = np.array(hosts)
    win_of_flow = np.repeat(np.arange(len(store)), np.diff(store.flow_ptr))
    node0 = store.node_ptr[win_of_flow]
    assert (store.src < np.diff(store.node_ptr)[win_of_flow]).all()
    assert (store.dst < np.diff(store.node_ptr)[win_of_flow]).all()
    np.testing.assert_array_equal(hosts[store.node_host[node0 + store.src]], df["IPV4_SRC_ADDR"].astype(str))
    np.testing.assert_array_equal(hosts[store.node_host[node0 + store.dst]], df["IPV4_DST_ADDR"].astype(str))


def test_windows_nodes_and_time(store, source):
    df = source["df"]
    w = df["FLOW_START_MILLISECONDS"].to_numpy() // WINDOW_MS
    win_of_flow = np.repeat(np.arange(len(store)), np.diff(store.flow_ptr))
    np.testing.assert_array_equal(store.windows["window"].to_numpy()[win_of_flow], w)
    t_rel = (df["FLOW_START_MILLISECONDS"].to_numpy() - w * WINDOW_MS) / WINDOW_MS
    np.testing.assert_allclose(store.t_rel, t_rel, atol=1e-3)
    assert (np.asarray(store.t_rel) >= 0).all() and (np.asarray(store.t_rel) <= 1).all()
    for p in range(len(store)):
        a, b = store.flow_ptr[p], store.flow_ptr[p + 1]
        ips = set(df["IPV4_SRC_ADDR"].astype(str)[a:b]) | set(df["IPV4_DST_ADDR"].astype(str)[a:b])
        hosts = store.node_host[store.node_ptr[p]:store.node_ptr[p + 1]]
        assert len(hosts) == len(set(hosts.tolist())) == len(ips) == store.windows["n_nodes"][p]


def test_features_labels_and_vocab(store, source):
    df = source["df"]
    np.testing.assert_allclose(np.asarray(store.x_num, np.float32), source["scaler"].transform(df),
                               rtol=2e-3, atol=2e-3)
    classes = np.array(store.classes)
    assert classes[0] == "Benign"
    np.testing.assert_array_equal(classes[store.y_attack], df["Attack"].astype(str))
    np.testing.assert_array_equal(np.array(store.families)[store.y_family], df["Family"].astype(str))
    assert store.x_cat[source["first_test"], 0] == 0  # protocol 47 never seen in training
    assert (np.asarray(store.x_cat[:, 0]) > 0).sum() == len(df) - 1
    assert np.asarray(store.x_cat).max(axis=0).tolist() < store.meta["cat_cardinality"]


def test_window_table_and_segments(store, source):
    win = store.windows
    np.testing.assert_array_equal(win["split"], source["win"]["split"].astype(str))
    np.testing.assert_array_equal(win["n_flows"], source["win"]["flows"])
    np.testing.assert_array_equal(win["attack_flows"], source["win"]["attack_flows"])
    for _, seg in win.groupby("segment"):
        assert seg["split"].nunique() == 1
        assert np.diff(seg["window"]).max(initial=1) <= store.meta["max_gap_windows"]
    # the 20-minute capture pause on day 1 starts a new segment
    w = win["window"].to_numpy()
    pause = np.flatnonzero(np.diff(w) > 5)
    assert (win["segment"].to_numpy()[pause + 1] != win["segment"].to_numpy()[pause]).all()


def test_build_does_not_depend_on_batch_size(store, source, tmp_path):
    d = source["dir"]
    other = GraphStore(build_store(d / "clean.parquet", d / "windows.parquet", d / "scaler.json", tmp_path / "s",
                                   batch_rows=100_000))
    for a in GraphStore.ARRAYS:
        np.testing.assert_array_equal(getattr(store, a), getattr(other, a))
    np.testing.assert_array_equal(store.node_ptr, other.node_ptr)
    np.testing.assert_array_equal(store.node_host, other.node_host)


def test_day_filter_keeps_row_ids(source, tmp_path):
    d, df = source["dir"], source["df"]
    s = GraphStore(build_store(d / "clean.parquet", d / "windows.parquet", d / "scaler.json", tmp_path / "s",
                               days=["2018-02-15"], batch_rows=64))
    day = (df["FLOW_START_MILLISECONDS"] // WINDOW_MS * WINDOW_MS).astype("datetime64[ms]").dt.strftime("%Y-%m-%d")
    np.testing.assert_array_equal(s.row, np.flatnonzero(day == "2018-02-15"))
    np.testing.assert_array_equal(np.array(s.classes)[s.y_attack], df["Attack"].astype(str).to_numpy()[s.row])


@pytest.mark.parametrize("length,stride,offset", [(10, 10, 0), (10, 10, 3), (10, 5, 0), (4, 1, 0), (1, 1, 0)])
def test_chunks_score_every_window_once(store, length, stride, offset):
    win = store.windows
    for split in ["train", "val", "test"]:
        chunks = make_chunks(win, split, length, stride, offset)
        scored = np.concatenate([pos[sf:] for pos, sf in chunks])
        np.testing.assert_array_equal(np.sort(scored), store.positions(split))
        for pos, sf in chunks:
            assert 1 <= len(pos) <= length and 0 <= sf < len(pos)
            assert len(pos) - sf <= stride
            assert np.all(np.diff(pos) == 1)  # consecutive windows ...
            assert win["segment"][pos].nunique() == 1  # ... of a single segment, hence a single split
            assert (win["split"][pos] == split).all()


def test_collate_builds_a_valid_batch_graph(store):
    ds = WindowSequenceDataset(store, "train", length=6, stride=3)
    b = collate([ds[0], ds[1], ds[len(ds) - 1]])
    E, N, W = len(b["src"]), len(b["node_win"]), len(b["win_seq"])
    assert b["x_num"].shape == (E, len(store.meta["numeric_features"])) and b["x_num"].dtype == torch.float32
    assert int(b["src"].max()) < N and int(b["dst"].max()) < N
    assert torch.equal(b["node_win"][b["src"]], b["edge_win"])
    assert torch.equal(b["node_win"][b["dst"]], b["edge_win"])
    assert int(b["edge_win"].max()) == W - 1 and b["n_seq"] == 3
    assert torch.equal(b["scored"], b["win_scored"][b["edge_win"]])
    np.testing.assert_array_equal(b["y_attack"].numpy(), store.y_attack[b["row"].numpy()])


def test_subsample_keeps_a_consistent_graph(store):
    p = int(np.argmax(store.windows["n_flows"]))
    g = store.window(p)
    s = subsample_window(g, 10, np.random.default_rng(0))
    assert len(s["src"]) == 10 and s["n_nodes"] == len(s["node_host"])
    assert set(np.r_[s["src"], s["dst"]].tolist()) == set(range(s["n_nodes"]))
    keep = np.flatnonzero(np.isin(g["row"], s["row"]))
    np.testing.assert_array_equal(s["node_host"][s["src"]], g["node_host"][g["src"][keep]])
    np.testing.assert_array_equal(s["node_host"][s["dst"]], g["node_host"][g["dst"][keep]])


def test_host_context_by_hand():
    # nodes 0, 1, 2; flows 0->1, 0->1, 0->2, 2->1
    x = torch.tensor([[1.0], [3.0], [5.0], [7.0]])
    b = {"x_num": x, "src": torch.tensor([0, 0, 0, 2]), "dst": torch.tensor([1, 1, 2, 1]),
         "node_win": torch.zeros(3, dtype=torch.long)}
    c = host_context(b)
    stats = torch.expm1(c[:, :7]).round()
    #               out(s) in(s) out(d) in(d) fanout(s) fanin(d) pair
    expect = torch.tensor([[3, 0, 0, 3, 2, 2, 2],
                           [3, 0, 0, 3, 2, 2, 2],
                           [3, 0, 1, 1, 2, 1, 1],
                           [1, 1, 0, 3, 1, 2, 1]], dtype=torch.float32)
    assert torch.equal(stats, expect)
    # leave-one-out mean of the source's other outgoing flows, then of the destination's other incoming flows
    assert torch.allclose(c[:, 7], torch.tensor([4.0, 3.0, 2.0, 0.0]))
    assert torch.allclose(c[:, 8], torch.tensor([5.0, 4.0, 0.0, 2.0]))
