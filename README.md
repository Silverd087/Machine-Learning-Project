# Temporal Graph Transformer for Network Intrusion Detection

CS495 Deep Learning project, Fall 2026. Temporal Graph Transformer with generative anomaly modeling
(a conditional VAE) for multi-class and unseen-attack network intrusion detection on NetFlow data.
See `CS495_Deliverable1_Project_Proposal.docx` for the full proposal.

## Layout

```
notebooks/
  Deliverable2_Dataset_Preprocessing.ipynb   acquisition, cleaning, labeling, EDA, split, scaling
  Train_on_GPU_Colab.ipynb                   graphs, training and evaluation on a Colab GPU (E1 only)
  Full_Run_Colab.ipynb                       every experiment E1-E5 on Colab, resumable, results saved to Drive
src/                      reusable modules (the notebook embeds identical copies of the first three)
  cleaning.py             load + clean_netflow() + label taxonomy
  splits.py               leakage-safe per-episode temporal split on 60 s windows
  preprocess.py           model feature selection + log1p/standard scaler (fit on train)
  graphs.py               60 s window graphs (hosts = nodes, flows = edges), streamed to memory-mapped arrays
  sequences.py            chunks of L consecutive windows, batch packing, host context for the VAE
  layers.py               hand-written multi-head attention, Transformer block, scatter helpers
  tgt.py                  Core Model A: Temporal Graph Transformer
  cvae.py                 Core Model B: conditional VAE
  baselines_nn.py         BiLSTM and per-flow Transformer baselines
  train_tgt.py            train / evaluate the Graph Transformer and the neural baselines (E1, E2, E4)
  train_cvae.py           train the VAE on benign flows, thresholds at 1% / 5% benign FPR
  baselines.py            Random Forest and XGBoost baselines
  decision.py             classifier + VAE decision rule, host-level alerts
  evaluate.py             all metrics for one classifier + VAE pair on one split (E1, E3, E4)
  predict.py              run any checkpoint on any store (cross-dataset, E3)
  benchmark.py            latency per window and peak memory (E5)
  metrics.py              macro F1, per-class P/R, confusion matrix, PR-AUC, AUROC, thresholds
  pipeline.py             CSV -> cleaning -> graphs -> both models -> gate (used by the app and the API)
  make_demo_sample.py     cut a small demo CSV out of the test period
  clean_like_training.py  clean another NetFlow-v3 CSV with the training constant columns (E3)
app/
  streamlit_app.py        dashboard: experiment results, live detection, inference API client
  results.py, network.py  its result charts and traffic graph
  api.py                  inference API (FastAPI)
tests/                    unit and end-to-end tests on synthetic NetFlow data (pytest)
reports/
  cleaning_report.json    cleaning numbers
  preprocessing_config.json  split settings, feature lists, split sizes
  eda/                    figures and eda_stats.json
dataset/                  raw data (not in git)
data/processed/           cleaned Parquet, split tables, scaler (not in git)
data/graphs/              graph stores built by graphs.py (not in git)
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

For GPU training install a CUDA build of PyTorch, e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu126`, or use
`notebooks/Train_on_GPU_Colab.ipynb` on Google Colab.

## Graphs and sequences

```bash
python src/graphs.py data/processed/NF-CICIDS2018-v3_clean.parquet data/processed/windows_60s_splits.parquet \
    data/processed/scaler_log1p_standard.json data/graphs/cicids2018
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
- PROTOCOL / L7_PROTO vocabularies come from training flows only (index 0 = unseen). The store's `meta.json`
  also keeps the scaler statistics, so every checkpoint carries everything needed to preprocess new data.
- The proposal mentions sequences "per monitored subnet". The EDA showed a whole window (about 600 hosts,
  3,000 flows) fits in one graph, so windows cover the whole monitored network; this keeps cross-subnet edges.

## Models

**Core Model A, Temporal Graph Transformer** (`tgt.py`): per window, 2 layers of edge-gated message passing
(edges updated from both endpoints, gated messages to the destination and back to the source) followed by
multi-head self-attention over the window's hosts; window readout; 4 causal temporal Transformer layers over
the L window embeddings; per-flow classifier on [flow, source host, destination host, window context].
d = 128, 4 heads, 2.1M parameters. Attention is written by hand (`layers.py`).

**Core Model B, conditional VAE** (`cvae.py`): trained on benign training flows only. Input: the flow's
features; condition: its host context in the window (degrees, fan-in/out, flows on the same host pair, and
leave-one-out mean features of the source's other outgoing and the destination's other incoming flows, so the
decoder cannot copy the flow from its condition). Latent dimension 16. Anomaly score = reconstruction NLL + KL
(negative ELBO with z = mu). Model selection uses the validation AUROC, hence attack labels; thresholds are the 99th and 95th
percentiles of benign validation scores (1% and 5% FPR).

**Decision logic** (`decision.py`, proposal section 5): known attack when the classifier's top class is an
attack with p > 0.5 (flagged high-anomaly if the VAE score is also above threshold); unknown attack when the
VAE score is above threshold and the top probability is below 0.5; benign otherwise.
Note for E4: with this rule a confident "benign" from the classifier is never overridden by the VAE, and an
attack family the classifier never saw is usually called benign with confidence. `evaluate.py` therefore also
reports the variant `override_benign` (VAE alert turns a confident benign into an unknown attack). On the
synthetic test data the literal rule detects 0% of the held-out family and the variant detects some of it;
we should decide which rule the report uses once the real E4 numbers are in.

**Baselines**: Random Forest and XGBoost per flow (`baselines.py`), BiLSTM over the same windowed sequences and
a per-flow Transformer over feature tokens (`baselines_nn.py`, trained by `train_tgt.py --model`), and the
Graph Transformer without the VAE (the `classifier` section of every evaluation report).

Training: AdamW with warmup and cosine decay, class-weighted cross-entropy (weights = count^-0.5) or focal loss
(`--focal-gamma`), early stopping on validation macro-F1, mixed precision on GPU.

## Experiments

```bash
S=data/graphs/cicids2018

# E1, in-domain multi-class
python src/train_tgt.py $S runs/tgt
python src/train_cvae.py $S runs/cvae
python src/baselines.py $S runs/rf --model rf
python src/baselines.py $S runs/xgb --model xgb
python src/train_tgt.py $S runs/bilstm --model bilstm
python src/train_tgt.py $S runs/flowtf --model flow_transformer --length 1 --max-edges 2048
python src/evaluate.py $S --classifier runs/tgt --vae runs/cvae --out runs/eval/tgt       # also for each baseline

# E2, ablations (the VAE ablation is the classifier-only section of the E1 report)
python src/train_tgt.py $S runs/tgt_no_graph --n-graph 0
python src/train_tgt.py $S runs/tgt_no_temporal --n-temporal 0

# E3, cross-dataset: clean NF-UNSW-NB15-v3 with the training settings, build its store with the training vocab
python src/clean_like_training.py dataset/unsw/NF-UNSW-NB15-v3.csv data/processed/NF-UNSW-NB15-v3_clean.parquet \
    reports/cleaning_report_unsw.json
python src/graphs.py data/processed/NF-UNSW-NB15-v3_clean.parquet none data/processed/scaler_log1p_standard.json \
    data/graphs/unsw --reference $S
python src/predict.py runs/tgt/best.pt data/graphs/unsw runs/unsw/preds_test.npz
python src/predict.py runs/cvae/best.pt data/graphs/unsw runs/unsw/scores_test.npz
python src/evaluate.py data/graphs/unsw --classifier runs/tgt --vae runs/cvae \
    --preds runs/unsw/preds_test.npz --scores runs/unsw/scores_test.npz --out runs/eval/unsw

# E4, held-out families (one fold per family; the VAE is not retrained)
for f in dos_ddos brute_force web_attack infiltration_botnet; do
  python src/train_tgt.py $S runs/tgt_wo_$f --holdout-family $f
  python src/evaluate.py $S --classifier runs/tgt_wo_$f --vae runs/cvae --out runs/eval/wo_$f
done

# E5, efficiency
python src/benchmark.py $S runs/tgt/best.pt runs/cvae/best.pt runs/bilstm/best.pt runs/flowtf/best.pt \
    --out runs/e5_efficiency.json
```

Every evaluation writes `report.json` (classifier per-class P/R/F1, confusion matrix, PR-AUC; family-level and
binary F1; VAE AUROC and FPR at 95% detection; per threshold and rule: precision, recall, benign FPR, decision
shares per class, held-out family detection, host-alert precision and false alerts per hour) and a
`summary.md` table.

Cost: a Graph Transformer step takes about 10 s on a laptop CPU (2 chunks of 10 windows of ~3,000 flows), so
an epoch on the full training split is about 40 minutes on CPU; use a GPU, or `--max-edges` and a `--days`
store for development runs.

## Demo

Needs the trained checkpoints `runs/tgt/best.pt` and `runs/cvae_l8/best.pt` (or `runs/cvae/best.pt`), and the metric files in `runs/` for the
results page (`runs.zip` from `Full_Run_Colab.ipynb` has the metrics but not the checkpoints; copy those from Drive).

```bash
# once: a small CSV from the test period (12 windows, about 40,000 flows)
python src/make_demo_sample.py data/processed/NF-CICIDS2018-v3_clean.parquet \
    data/processed/windows_60s_splits.parquet data/demo/demo_flows.csv

python -m streamlit run app/streamlit_app.py            # dashboard
python -m uvicorn app.api:app --port 8010               # API, in a second terminal; docs at /docs
```

- **Experiment results**: model comparison, ablations, per-class F1, confusion matrix, VAE, gate rules, held-out
  families and efficiency, read from `runs/`. Experiments without results yet are marked as missing.
- **Live detection**: for every flow, the classifier's decision, the VAE's decision and the gate's final verdict with
  the reason; the traffic graph of any 60 s window coloured by either model, the gate or the true label; host alerts.
  Changing the gate settings does not run the models again.
- **Inference API**: `POST /predict` (JSON) and `POST /predict/csv` return the same three decisions per flow. Send
  whole windows: the Graph Transformer reads a flow in the context of its window and the windows before it.

The gate (`decision.py`) has four rules. `gated` makes a flow a *known attack* when the classifier names an attack with
p > 0.5. Otherwise, when the VAE score is above its threshold, it is an *unknown attack* if the classifier is unsure
(p < 0.5) or calls it benign with p < 0.9. Everything else is benign. `cautious`, the default, also keeps an attack call
with p <= 0.5 as an unknown attack when the VAE sees nothing unusual. It was added after the E4 test results, so compare it
with the original rules `proposal`, `gated` and `override_benign` rather than reading it alone.

## Tests

```bash
python -m pytest -q tests
```

All on synthetic flows: graph store (every flow stored once and in order, edges point to the right hosts, one
node per host per window, features and labels match the source, unseen categories map to 0, independent of
batch size, day subsets keep row ids); sequences (every window scored exactly once, no chunk crosses a
segment, consistent batch graph, held-out classes removed, host context by hand); models (attention equals
PyTorch's reference, causal masking, chunk independence, node-permutation invariance, i.e. no host identity);
end-to-end runs of every script (training, VAE thresholds hit their target FPR, tree baselines, E4 fold and
evaluation, predict reproduces training outputs, cross-dataset store, benchmark, app pipeline, Streamlit app).

## Status

- [x] Deliverable 1: proposal
- [x] Deliverable 2: dataset and preprocessing notebook
- [x] Graph and sequence construction (with unit tests)
- [x] Temporal Graph Transformer, conditional VAE, decision logic (code and tests)
- [x] Baselines: Random Forest, XGBoost, BiLSTM, per-flow Transformer (code and tests)
- [x] Experiment scripts for E1–E5, dashboard and inference API (tested on synthetic data)
- [ ] Training runs on the real data and E1–E5 results
- [ ] Multimodal packet branch (needs the CIC-IDS2017 PCAPs; go/no-go December 4)
- [ ] Report
