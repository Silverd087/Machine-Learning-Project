"""Collect every run under a runs/ directory into the cross-experiment tables the report needs.

Each experiment script writes its own metrics_{split}.json (classifier / baseline) or an evaluate.py
report.json (classifier + VAE decisions). This script reads whatever is present and builds four comparison
views, skipping anything missing so it is useful while results are still arriving:

  1. Classification       every model's accuracy / macro-F1 / binary-F1 / macro PR-AUC on the test split
                          (E1 model vs. RF, XGBoost, BiLSTM, flow-Transformer, and the E2 ablation variants)
  2. Decision rules       for every evaluate.py report: precision / recall / F1 / benign FPR / host-alert
                          precision / false-alerts-per-hour at each VAE threshold and rule
  3. Held-out families    (E4) per evaluation that held a family out: the share of the held-out family detected
  4. Efficiency           (E5) ms/window, flows/s and peak memory per checkpoint

Usage:
    python src/aggregate.py runs --out runs/RESULTS.md
"""
import argparse
import json
from pathlib import Path


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def model_rows(runs):
    """One row per directory that holds a trained model's test metrics (train_tgt.py / baselines.py)."""
    rows = []
    for d in sorted(p for p in runs.iterdir() if p.is_dir() and p.name != "eval"):
        m = load(d / "metrics_test.json")
        if m is None:
            continue
        rows.append({"model": d.name, "accuracy": m.get("accuracy"), "macro_f1": m.get("macro_f1"),
                     "binary_f1": m.get("binary_f1"), "macro_pr_auc": m.get("macro_pr_auc")})
    return rows


def eval_reports(runs):
    """(name, report) for every evaluate.py output under runs/eval/."""
    base = runs / "eval"
    out = []
    if base.is_dir():
        for d in sorted(p for p in base.iterdir() if p.is_dir()):
            rep = load(d / "report.json")
            if rep is not None:
                out.append((d.name, rep))
    return out


def num(x, fmt="{:.4f}", dash="-"):
    return dash if x is None else fmt.format(x)


def table(header, rows):
    line = "| " + " | ".join(header) + " |"
    sep = "|" + "|".join(["---"] * len(header)) + "|"
    body = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([line, sep] + body)


def build(runs, efficiency_path):
    models = model_rows(runs)
    evals = eval_reports(runs)
    out = {"models": models, "evaluations": {}, "efficiency": load(efficiency_path)}
    md = ["# Results\n"]

    md.append("## 1. Classification (test split)\n")
    if models:
        rows = [[m["model"], num(m["accuracy"]), num(m["macro_f1"]), num(m["binary_f1"]), num(m["macro_pr_auc"])]
                for m in models]
        md.append(table(["model", "accuracy", "macro-F1", "binary-F1", "macro PR-AUC"], rows))
    else:
        md.append("_No model metrics found._")
    md.append("")

    md.append("## 2. Decision rules (classifier + VAE)\n")
    rule_rows = []
    for name, rep in evals:
        out["evaluations"][name] = {
            "classifier_macro_f1": rep.get("classifier", {}).get("macro_f1"),
            "classifier_family_macro_f1": rep.get("classifier_family", {}).get("macro_f1"),
            "vae_auroc": rep.get("vae", {}).get("auroc"), "held_out_classes": rep.get("held_out_classes", [])}
        for key, r in rep.get("decision", {}).items():
            h = r.get("hosts", {})
            held = (r.get("held_out") or {}).get("detected")
            rule_rows.append([name, key, num(r.get("precision")), num(r.get("recall")), num(r.get("f1")),
                              num(r.get("benign_fpr")), num(held), num(h.get("alert_precision")),
                              num(h.get("false_alerts_per_hour"), "{:.1f}")])
    if rule_rows:
        md.append(table(["eval", "threshold/rule", "precision", "recall", "F1", "benign FPR",
                         "held-out det.", "host alert prec.", "false alerts/h"], rule_rows))
    else:
        md.append("_No evaluation reports found._")
    md.append("")

    md.append("## 3. Held-out families (E4)\n")
    e4 = []
    for name, rep in evals:
        held_classes = rep.get("held_out_classes", [])
        if not held_classes:
            continue
        for key, r in rep.get("decision", {}).items():
            ho = r.get("held_out") or {}
            if ho.get("detected") is not None:
                e4.append([name, ", ".join(held_classes), key, f"{ho.get('flows', 0):,}", num(ho.get("detected"))])
    md.append(table(["eval", "held-out classes", "threshold/rule", "flows", "detected"], e4) if e4
              else "_No held-out-family evaluations found._")
    md.append("")

    md.append("## 4. Efficiency (E5)\n")
    eff = out["efficiency"]
    if eff:
        rows = [[e.get("kind", "?"), f"{e.get('parameters', 0):,}", num(e.get("ms_per_window"), "{:.2f}"),
                 num(e.get("flows_per_second"), "{:.0f}"), num(e.get("peak_memory_mb"), "{:.1f}")] for e in eff]
        md.append(table(["model", "parameters", "ms/window", "flows/s", "peak MB"], rows))
    else:
        md.append("_No efficiency results found._")
    md.append("")
    return "\n".join(md), out


def main():
    ap = argparse.ArgumentParser(description="Aggregate runs/ into comparison tables")
    ap.add_argument("runs", help="runs directory")
    ap.add_argument("--efficiency", help="E5 json (default: <runs>/e5_efficiency.json)")
    ap.add_argument("--out", help="markdown output path (default: <runs>/RESULTS.md)")
    a = ap.parse_args()
    runs = Path(a.runs)
    eff = a.efficiency or runs / "e5_efficiency.json"
    md, out = build(runs, eff)
    (Path(a.out) if a.out else runs / "RESULTS.md").write_text(md)
    (runs / "results.json").write_text(json.dumps(out, indent=1))
    print(md)


if __name__ == "__main__":
    main()
