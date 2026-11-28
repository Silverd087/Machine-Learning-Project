# Temporal Graph Transformer for Network Intrusion Detection

CS495 Deep Learning project, Fall 2026. Temporal Graph Transformer with generative anomaly modeling
(a conditional VAE) for multi-class and unseen-attack network intrusion detection on NetFlow data.
See `CS495_Deliverable1_Project_Proposal.docx` for the full proposal.

## Layout

```
notebooks/
  Deliverable2_Dataset_Preprocessing.ipynb   acquisition, cleaning, labeling, EDA, split, scaling
src/                      reusable modules (the notebook embeds identical copies)
  cleaning.py             load + clean_netflow() + label taxonomy
  splits.py               leakage-safe per-episode temporal split on 60 s windows
  preprocess.py           model feature selection + log1p/standard scaler (fit on train)
  graphs.py               60 s window graphs (hosts = nodes, flows = edges), streamed to memory-mapped arrays
  sequences.py            chunks of L consecutive windows, batch packing, host context for the VAE
  layers.py               hand-written multi-head attention, Transformer block, scatter helpers
  tgt.py                  Core Model A: Temporal Graph Transformer
  metrics.py              macro F1, per-class P/R, confusion matrix, PR-AUC, class weights
  train_tgt.py            training / evaluation of the Graph Transformer (E1, E2 ablations by flags)
tests/                    unit tests on synthetic NetFlow data (pytest)
reports/
  cleaning_report.json    cleaning numbers
  preprocessing_config.json  split settings, feature lists, split sizes
  eda/                    figures and eda_stats.json
dataset/                  raw data (not in git)
data/processed/           cleaned Parquet, split tables, scaler (not in git)
data/graphs/              graph store built by graphs.py (not in git)
runs/                     checkpoints, metrics and predictions (not in git)
```

## Data

The datasets are not in the repository. Download **NF-CSE-CIC-IDS2018-v3** from the University of
Queensland NetFlow datasets (https://espace.library.uq.edu.au/view/UQ:ece9b83) and extract it so that
`dataset/data/NF-CICIDS2018-v3.csv` exists. The notebook verifies the SHA-1 checksums.

## Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Deliverable2_Dataset_Preprocessing.ipynb   # Run All: ~25 min, ~12 GB RAM
```

Outputs:

- `data/processed/NF-CICIDS2018-v3_clean.parquet`
- `data/processed/flow_splits.parquet`
- `data/processed/windows_60s_splits.parquet`
- `data/processed/scaler_log1p_standard.json`
- the reports above

## Graphs and sequences

```bash
python src/graphs.py data/processed/NF-CICIDS2018-v3_clean.parquet data/processed/windows_60s_splits.parquet     data/processed/scaler_log1p_standard.json data/graphs/cicids2018
# development subset (proposal risk plan): add  --days 2018-02-14,2018-02-15
```

- One directed multigraph per 60 s window: hosts are nodes, every flow is an edge with its full scaled feature
  vector. Nodes are anonymous (no IP or raw-port features, EDA 6.8); host ids are kept only for host-level alerts.
- Streams the Parquet in batches (default 500k rows), so it runs in a few GB of RAM. Output is about 2.2 GB of
  memory-mapped `.npy` arrays; row `i` of the store is row `i` of the cleaned Parquet.
- A *segment* is a run of windows of one split with no pause over 5 minutes. A sample is a chunk of up to
  L = 10 consecutive windows inside one segment, so no sample crosses a split boundary or a gap window.
  Training chunks do not overlap (random offset each epoch); evaluation chunks score L/2 windows with the
  previous L/2 as context, and every window is scored exactly once.
- PROTOCOL / L7_PROTO vocabularies come from training flows only (index 0 = unseen).

## Temporal Graph Transformer (Core Model A)

```bash
python src/train_tgt.py data/graphs/cicids2018 runs/tgt                  # E1
python src/train_tgt.py data/graphs/cicids2018 runs/tgt_no_temporal --n-temporal 0   # E2 ablations
python src/train_tgt.py data/graphs/cicids2018 runs/tgt_no_graph --n-graph 0
```

2 graph layers (edge-gated message passing + self-attention over the window's hosts), 4 causal temporal
Transformer layers over the window embeddings, d = 128, 4 heads, 2.1M parameters. Attention is written by hand
(`layers.py`). Loss: class-weighted cross-entropy (weights = count^-0.5) or focal (`--focal-gamma`); AdamW,
warmup + cosine, early stopping on validation macro-F1, mixed precision on GPU. A run writes `best.pt`,
`metrics_{val,test}.json` and `preds_{val,test}.npz` (per-flow class probabilities for the decision logic).

Cost: about 10 s per training step on a laptop CPU (2 chunks of 10 windows of ~3,000 flows), about 40 minutes
per epoch on the full training split. Use a CUDA build of PyTorch, or `--max-edges` and `--days` for
development runs.

## Tests

```bash
python -m pytest -q tests
```

Checks on synthetic flows: every flow stored once and in order, edges point to the right hosts, one node per
host per window, features and labels match the source, unseen categories map to 0, the result does not depend
on the batch size, chunks score every window exactly once without crossing segments, the batch graph is
consistent, host context by hand, attention matches PyTorch's reference, causal masking, chunk independence,
node-permutation invariance (no host identity), and an end-to-end training run.

## Status

- [x] Deliverable 1: proposal
- [x] Deliverable 2: dataset and preprocessing notebook
- [x] Graph and sequence construction (with unit tests)
- [x] Temporal Graph Transformer (code and tests; full training run pending)
- [ ] Conditional VAE, decision logic, baselines (RF, XGBoost, BiLSTM, per-flow Transformer)
- [ ] Experiments E1–E5, Streamlit demo, report
