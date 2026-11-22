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
reports/
  cleaning_report.json    cleaning numbers
  preprocessing_config.json  split settings, feature lists, split sizes
  eda/                    figures and eda_stats.json
dataset/                  raw data (not in git)
data/processed/           cleaned Parquet, split tables, scaler (not in git)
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

## Status

- [x] Deliverable 1: proposal
- [x] Deliverable 2: dataset and preprocessing notebook
- [ ] Graph and sequence construction
- [ ] Temporal Graph Transformer, conditional VAE, decision logic, baselines
- [ ] Experiments E1–E5, Streamlit demo, report
