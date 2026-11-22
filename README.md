# Temporal Graph Transformer for Network Intrusion Detection

CS495 Deep Learning project, Fall 2026. Temporal Graph Transformer with generative anomaly modeling
(a conditional VAE) for multi-class and unseen-attack network intrusion detection on NetFlow data.
See `CS495_Deliverable1_Project_Proposal.docx` for the full proposal.

## Layout

```
src/
  profile_raw.py      profile the raw CSV (read-only)
  cleaning.py         cleaning pipeline + reusable clean_netflow() function
  validate_clean.py   independent checks on the cleaned output
  eda.py              exploratory analysis, figures and stats
reports/
  cleaning_summary.md     cleaning results and findings
  cleaning_report.json    full cleaning numbers
  raw_profile.json        raw per-column profile
  eda/                    EDA write-up (eda_summary.md), figures, stats
dataset/                  raw data (not in git)
data/processed/           cleaned Parquet (not in git)
```

## Data

The datasets are not in the repository. Download **NF-CSE-CIC-IDS2018-v3** from the University of
Queensland NetFlow datasets (https://espace.library.uq.edu.au/view/UQ:ece9b83) and extract it so that
`dataset/data/NF-CICIDS2018-v3.csv` exists.

## Setup and run

```bash
pip install -r requirements.txt

python src/profile_raw.py dataset/data/NF-CICIDS2018-v3.csv reports/raw_profile.json        # ~5 min
mkdir -p data/processed
python src/cleaning.py dataset/data/NF-CICIDS2018-v3.csv \
       data/processed/NF-CICIDS2018-v3_clean.parquet reports/cleaning_report.json           # ~15 min, ~10 GB RAM
cd src
python validate_clean.py ../data/processed/NF-CICIDS2018-v3_clean.parquet ../reports/cleaning_report.json
python eda.py ../data/processed/NF-CICIDS2018-v3_clean.parquet ../reports/eda                 # ~3 min
```

## Status

- [x] Data cleaning (20,115,529 → 19,487,055 rows), see `reports/cleaning_summary.md`
- [x] EDA, see `reports/eda/eda_summary.md`
- [ ] Temporal splits, graph and sequence construction
- [ ] Random Forest / XGBoost baselines
- [ ] Temporal Graph Transformer, conditional VAE, decision logic
- [ ] Experiments E1–E5, Streamlit demo
