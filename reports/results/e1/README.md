# E1 results: Temporal Graph Transformer + conditional VAE

First full training run on NF-CSE-CIC-IDS2018-v3, run with `notebooks/Train_on_GPU_Colab.ipynb` on a Colab GPU.
These are the small metric files from `runs/` (checkpoints and prediction arrays stay in the team's Google Drive).

| file | from |
|---|---|
| `tgt_*.json` | `runs/tgt/` (config, per-epoch history, validation and test metrics, store metadata) |
| `cvae_*.json` | `runs/cvae/` (config, history, validation and test metrics, thresholds) |
| `eval_report.json`, `eval_summary.md` | `runs/eval/tgt/` (`src/evaluate.py` with the TGT and the VAE) |

## Headline numbers (test period, 3,255,465 flows, 28.9 hours)

Graph Transformer, 30 epochs, about 56 s per epoch; best validation macro-F1 0.877 at epoch 29 (early stopping did not trigger).

| metric | test |
|---|---|
| macro-F1, 15 classes | 0.751 |
| macro PR-AUC, 15 classes | 0.823 |
| macro-F1, 5 families | 0.880 |
| binary F1, attack vs benign | 0.944 |
| accuracy | 0.989 |

Family F1: benign 0.995, DoS/DDoS 0.989, brute force 0.953, web attack 0.812, infiltration/botnet 0.650.
Weakest classes: SQL injection 0.000 (43 test flows, all predicted as web brute force or XSS), XSS 0.439, infiltration 0.468,
GoldenEye 0.510 (1,035 of 1,579 predicted as Slowloris), LOIC-UDP 0.622. SlowHTTPTest loses 3,980 of 12,410 flows to FTP brute force.

Conditional VAE (benign only, latent 16): AUROC 0.767, benign FPR at 95% detection 0.56. At the 1% benign-FPR threshold it flags
2.4% of attack flows, at 5% it flags 28.7%. High at 1%: LOIC-UDP, XSS, Slowloris, SQL injection. Low even at 5%: bot, infiltration,
LOIC-HTTP, HOIC, GoldenEye.

Decision rule (see `eval_summary.md`): the proposal rule at 1% FPR gives precision 0.903, recall 0.989, F1 0.944, host-alert
precision 0.446 and 97 false host alerts per hour. `override_benign` adds 0.0001 recall and raises false host alerts to 847 per
hour at 1% FPR (2,687 at 5%). With every attack class known, the VAE adds false alarms rather than detections; E4 (held-out
families) is the test of its value.

## Not run yet

Baselines (RF, XGBoost, BiLSTM, per-flow Transformer), E2 ablations, E3 (NF-UNSW-NB15-v3), E4 (held-out families), E5 (efficiency).
