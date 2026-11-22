"""Leakage-safe temporal train/val/test split on 60-second windows.

Why not one global chronological cut: in NF-CSE-CIC-IDS2018-v3 every attack is a short episode on its own
day, so a single cut leaves whole attack classes out of validation and test. Instead:

1. Flows are bucketed into 60 s windows by start time (the graph windows of the proposal).
2. Attack episodes are runs of windows containing attack flows on the same day, merged when the pause
   between attack windows is <= EPISODE_GAP_MIN minutes. Inside each episode, windows are split
   chronologically by cumulative attack-flow share: first 70% -> train, next 15% -> val, last 15% -> test.
3. Benign-only windows outside episodes are split chronologically per day by cumulative flow share
   (70/15/15).
4. Wherever the split changes between consecutive windows, the first window of the new segment becomes a
   "gap" window and is discarded, so train, val and test never touch in time.

Every split therefore holds the *later* part of each episode only in val/test (no look-ahead), and every
attack class appears in all three splits.
"""
import numpy as np
import pandas as pd

WINDOW_MS = 60_000
EPISODE_GAP_MIN = 30
RATIOS = (0.70, 0.15, 0.15)


def _cut(frac_before, ratios=RATIOS):
    """Map the share of items seen *before* a window to its split."""
    t1, t2 = ratios[0], ratios[0] + ratios[1]
    return np.where(frac_before < t1, "train", np.where(frac_before < t2, "val", "test"))


def make_window_splits(df, ratios=RATIOS, episode_gap_min=EPISODE_GAP_MIN, gap_windows=1):
    """Return one row per 60 s window: day, flows, attack_flows, episode, split."""
    w = (df["FLOW_START_MILLISECONDS"] // WINDOW_MS).to_numpy()
    win = (pd.DataFrame({"w": w, "lab": df["Label"].to_numpy()})
           .groupby("w")["lab"].agg(flows="size", attack_flows="sum"))
    win["day"] = pd.to_datetime(win.index * WINDOW_MS, unit="ms").strftime("%Y-%m-%d")
    win["episode"] = -1
    win["split"] = ""

    # attack episodes
    aw = win[win["attack_flows"] > 0]
    new_ep = (np.diff(aw.index, prepend=aw.index[0] - 10**9) > episode_gap_min) | (aw["day"] != aw["day"].shift())
    ep_of_attack_window = pd.Series(np.cumsum(new_ep) - 1, index=aw.index)
    for ep, idx in ep_of_attack_window.groupby(ep_of_attack_window).groups.items():
        span = win.loc[idx.min():idx.max()]  # include benign-only windows inside the episode span
        cum = span["attack_flows"].cumsum()
        frac_before = (cum - span["attack_flows"]) / span["attack_flows"].sum()
        win.loc[span.index, "episode"] = ep
        win.loc[span.index, "split"] = _cut(frac_before.to_numpy(), ratios)

    # benign-only windows outside episodes, per day
    rest = win[win["episode"] == -1]
    for _, d in rest.groupby("day"):
        cum = d["flows"].cumsum()
        frac_before = (cum - d["flows"]) / d["flows"].sum()
        win.loc[d.index, "split"] = _cut(frac_before.to_numpy(), ratios)

    # gap windows at every split change between consecutive windows
    s = win["split"].to_numpy().copy()
    change = np.r_[False, s[1:] != s[:-1]]
    gap = change.copy()
    for k in range(1, gap_windows):
        gap |= np.r_[np.zeros(k, bool), change[:-k]]
    s[gap] = "gap"
    win["split"] = s
    win.index.name = "window"
    return win


def assign_split(df, win):
    """Split label for every flow, from its start window."""
    w = df["FLOW_START_MILLISECONDS"] // WINDOW_MS
    return pd.Categorical(w.map(win["split"]), categories=["train", "val", "test", "gap"])
