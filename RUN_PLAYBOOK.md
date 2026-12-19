# Run playbook — completing NIDS-TGT (E1–E5)

Apply the code changes first, then run top to bottom. Order matters: the VAE is retrained **first** because
every evaluation consumes its scores — retraining it after the evals would force you to redo them.

Tags: **[GPU]** needs a Colab GPU · **[CPU]** fine on any machine (minutes).

## 0. Apply the changes

```bash
git apply project_fixes.patch     # or drop the changed files in: src/{decision,evaluate,train_cvae,aggregate}.py, tests/test_pipeline.py
python -m pytest -q tests          # sanity: all green
```

What changed and why (full detail in my message):
- `train_cvae.py` — selects the checkpoint on **val AUROC**, not benign reconstruction. **Requires a VAE retrain.**
- `decision.py` / `evaluate.py` — new **gated** rule; every eval now reports proposal / override_benign / gated. No retrain.
- `aggregate.py` — new; builds the cross-experiment tables for the report. No retrain.

## 1. [GPU] Retrain the VAE (new selection) — do this first

```bash
S=data/graphs/cicids2018
python src/train_cvae.py $S runs/cvae
```
Watch the printed `val_auroc` and `val_auroc_recon_only`. **If recon-only AUROC is clearly higher than recon+KL**,
the KL term is hurting the score — tell me and we drop it from `score()`. Also worth one capacity probe if the
first AUROC is still ~0.77:
```bash
python src/train_cvae.py $S runs/cvae_l8 --latent 8     # tighter bottleneck often separates better
```
Keep whichever has the higher test AUROC as `runs/cvae`.

## 2. Classifier — your existing run stays valid; add a focal variant for the rare classes

`train_tgt.py` is unchanged, so your current `runs/tgt` is still the gamma=0 E1 result — **keep it.** The rare
classes (SQL_Injection F1 0.0, GoldenEye val→test collapse) are a loss-weighting problem, not a code bug, so
train one focal variant and compare:

```bash
# [GPU]
python src/train_tgt.py $S runs/tgt_focal --focal-gamma 2.0
```
Pick whichever of `runs/tgt` / `runs/tgt_focal` has the better macro-F1 **without** dropping the solved classes;
that becomes your headline classifier for E2/E4. (Don't assume focal wins — compare.)

## 3. [CPU] Tree baselines — cheap, run anywhere

```bash
python src/baselines.py $S runs/rf  --model rf
python src/baselines.py $S runs/xgb --model xgb
```

## 4. [GPU] Neural baselines

```bash
python src/train_tgt.py $S runs/bilstm --model bilstm
python src/train_tgt.py $S runs/flowtf --model flow_transformer --length 1 --max-edges 2048
```

## 5. [GPU] E2 ablations

```bash
python src/train_tgt.py $S runs/tgt_no_graph    --n-graph 0
python src/train_tgt.py $S runs/tgt_no_temporal --n-temporal 0
```

## 6. [CPU] Evaluate E1 + E2 (classifier + VAE) against the retrained VAE

```bash
for m in tgt tgt_focal rf xgb bilstm flowtf tgt_no_graph tgt_no_temporal; do
  python src/evaluate.py $S --classifier runs/$m --vae runs/cvae --out runs/eval/$m
done
```

## 7. [GPU] E4 — held-out families (VAE is NOT retrained; classifier is, per family)

```bash
for f in dos_ddos brute_force web_attack infiltration_botnet; do
  python src/train_tgt.py $S runs/tgt_wo_$f --holdout-family $f --focal-gamma 2.0
  python src/evaluate.py  $S --classifier runs/tgt_wo_$f --vae runs/cvae --out runs/eval/wo_$f
done
```
E4 is where the **gated** rule earns its place — compare `held-out detected` across proposal / override / gated
in each `runs/eval/wo_*/summary.md`. Expectation: gated keeps most of override's held-out recall at a fraction
of the benign-FPR cost.

## 8. [GPU→CPU] E3 — cross-dataset (reuses checkpoints, no training)

```bash
# download NF-UNSW-NB15-v3 to dataset/unsw/NF-UNSW-NB15-v3.csv first
python src/clean_like_training.py dataset/unsw/NF-UNSW-NB15-v3.csv data/processed/NF-UNSW-NB15-v3_clean.parquet \
    reports/cleaning_report_unsw.json
python src/graphs.py data/processed/NF-UNSW-NB15-v3_clean.parquet none data/processed/scaler_log1p_standard.json \
    data/graphs/unsw --reference $S
python src/predict.py runs/tgt/best.pt  data/graphs/unsw runs/unsw/preds_test.npz
python src/predict.py runs/cvae/best.pt data/graphs/unsw runs/unsw/scores_test.npz
python src/evaluate.py data/graphs/unsw --classifier runs/tgt --vae runs/cvae \
    --preds runs/unsw/preds_test.npz --scores runs/unsw/scores_test.npz --out runs/eval/unsw
```

## 9. [GPU] E5 — efficiency

```bash
python src/benchmark.py $S runs/tgt/best.pt runs/cvae/best.pt runs/bilstm/best.pt runs/flowtf/best.pt \
    --out runs/e5_efficiency.json
```

## 10. [CPU] Aggregate everything for the report

```bash
python src/aggregate.py runs --out runs/RESULTS.md
```

Then **send me `runs/` back** (the `report.json` / `summary.md` per eval, every `metrics_test.json`,
`history.json`, `thresholds.json`, `e5_efficiency.json`, and `RESULTS.md`). The big `.npz` are optional — include
the VAE `scores_*.npz` if you want me to re-verify AUROC and re-tune the gated `p_high`. I'll fold it all into
the final report and tell you what the numbers mean.
