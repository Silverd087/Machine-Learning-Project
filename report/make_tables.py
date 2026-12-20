"""Write the report's result tables (report/tables/*.tex) from the metric files in runs/.

Nothing is typed by hand: an experiment without a metrics file is printed as "pending". Where the new Colab run
is missing, the Graph Transformer falls back to the first run (before the VAE fix) and is marked with a dagger.

Usage (from the repository root, after unzipping the Colab results into runs/):
    python report/make_tables.py
"""
import argparse
import json
from pathlib import Path

PENDING = r"\pending"
MODELS = [("rf", "Random Forest"), ("xgb", "XGBoost"), ("flowtf", "Per-flow Transformer"), ("bilstm", "BiLSTM"),
          ("tgt", "TGT (ours), early stopping"), ("tgt_focal", "TGT, focal loss, early stopping")]
FULL = [("first", "TGT, first run"), ("tgt_p30", "TGT, repeated without early stopping")]
ABLATIONS = [("tgt_no_graph", "TGT without graph layers"), ("tgt_no_temporal", "TGT without temporal layers")]
FAMILIES = [("dos_ddos", "DoS/DDoS"), ("brute_force", "Brute force"), ("web_attack", "Web attack"),
            ("infiltration_botnet", "Infiltration/botnet")]
CLASSES = {"Benign": "Benign", "Bot": "Bot", "Brute_Force_-Web": "Web brute force", "Brute_Force_-XSS": "XSS",
           "DDOS_attack-HOIC": "DDoS HOIC", "DDOS_attack-LOIC-UDP": "DDoS LOIC-UDP",
           "DDoS_attacks-LOIC-HTTP": "DDoS LOIC-HTTP", "DoS_attacks-GoldenEye": "DoS GoldenEye",
           "DoS_attacks-Hulk": "DoS Hulk", "DoS_attacks-SlowHTTPTest": "DoS SlowHTTPTest",
           "DoS_attacks-Slowloris": "DoS Slowloris", "FTP-BruteForce": "FTP brute force",
           "Infilteration": "Infiltration", "SQL_Injection": "SQL injection", "SSH-Bruteforce": "SSH brute force"}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def num(x, d=3):
    return PENDING if x is None else f"{x:.{d}f}"


def pct(x, d=1):
    return PENDING if x is None else f"{100 * x:.{d}f}"


def integer(x):
    return f"{x:,}".replace(",", "{,}")


def detection(c):
    """Precision, recall and benign FPR of a classifier alone, from its confusion matrix (benign is row 0)."""
    m = c["confusion"]
    flagged = [sum(r) - r[0] for r in m]
    tp, fp, attacks = sum(flagged[1:]), flagged[0], sum(map(sum, m[1:]))
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(attacks, 1), "benign_fpr": fp / max(sum(m[0]), 1)}


def tgt_source(runs, first):
    """The new run when it is complete, otherwise the first one; the flag says which."""
    new = load(runs / "tgt/metrics_test.json"), load(runs / "eval/tgt/report.json")
    if all(new):
        return *new, False
    return load(first / "tgt/metrics_test.json"), load(first / "eval/tgt/report.json"), True


def comparison_table(runs, first):
    tgt_m, tgt_e, old = tgt_source(runs, first)

    def row(key, name):
        root, name_ = (first, "tgt") if key == "first" else (runs, key)
        m, e = (tgt_m, tgt_e) if key == "tgt" else (load(root / name_ / "metrics_test.json"),
                                                    load(root / "eval" / name_ / "report.json"))
        hist = load(root / name_ / "history.json")
        m, e = m or {}, e or {}
        mark = r"$^\dagger$" if key == "tgt" and old else ""
        cells = [num(m.get("macro_f1")), num(m.get("macro_pr_auc")),
                 num(e.get("classifier_family", {}).get("macro_f1")), num(m.get("binary_f1")), num(m.get("accuracy"))]
        epochs = str(len(hist)) if hist else PENDING if not m else "--"
        return f"{name}{mark} & {epochs} & " + " & ".join(cells) + r" \\"

    return "\n".join([r"\begin{tabular}{lcccccc}", r"\toprule",
                      r"Model & Epochs & Macro-F1 & PR-AUC & Family F1 & Binary F1 & Accuracy \\", r"\midrule",
                      *[row(*m) for m in MODELS], r"\midrule", *[row(*m) for m in FULL + ABLATIONS], r"\bottomrule",
                      r"\end{tabular}"])


def per_class_table(runs, first):
    m, _, _ = tgt_source(runs, first)
    xgb = (load(runs / "xgb/metrics_test.json") or {}).get("per_class", {})
    labels = m["confusion_labels"]
    rows = []
    for k in sorted(labels, key=lambda k: -m["per_class"][k]["support"]):
        v, c = m["per_class"][k], m["confusion"][labels.index(k)]
        wrong = [(n, labels[j]) for j, n in enumerate(c) if j != labels.index(k)]
        n, to = max(wrong)
        share = n / max(sum(c), 1)
        error = f"{CLASSES[to]} ({100 * share:.1f}\\%)" if share >= 0.005 else "--"
        rows.append(f"{CLASSES[k]} & {integer(v['support'])} & {v['precision']:.3f} & {v['recall']:.3f} & "
                    f"{v['f1']:.3f} & {num(xgb.get(k, {}).get('f1'))} & {error} \\\\")
    return "\n".join([r"\begin{tabular}{lrccccl}", r"\toprule",
                      r" & & \multicolumn{3}{c}{TGT} & XGBoost & \\", r"\cmidrule(lr){3-5}",
                      r"Class & Test flows & Precision & Recall & F1 & F1 & Largest confusion of TGT \\", r"\midrule",
                      *rows, r"\bottomrule", r"\end{tabular}"])


def vae_table(runs, first):
    rows = []
    for d, name in [(first / "cvae", "First run, $k=16$, lowest benign score"),
                    (runs / "cvae", "$k=16$, best validation AUROC"),
                    (runs / "cvae_l8", "$k=8$, best validation AUROC")]:
        v, t = load(d / "metrics_val.json") or {}, load(d / "metrics_test.json") or {}
        th = t.get("thresholds", {})
        rows.append(" & ".join([name, num(v.get("auroc")), num(t.get("auroc")), pct(t.get("fpr_at_95_detection")),
                                *[pct(th.get(k, {}).get("attack_detection")) for k in ("fpr_0.01", "fpr_0.05")]])
                    + r" \\")
    return "\n".join([r"\begin{tabular}{lccccc}", r"\toprule",
                      r" & \multicolumn{2}{c}{AUROC} & FPR at 95\% & \multicolumn{2}{c}{Attacks flagged (\%)} \\",
                      r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
                      r"VAE and selection rule & Val. & Test & detection (\%) & $\tau_{1\%}$ & $\tau_{5\%}$ \\",
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def gate_table(runs, first):
    _, e, old = tgt_source(runs, first)
    mark = r"$^\dagger$" if old else ""

    def row(name, th, r, hosts):
        r, hosts = r or {}, hosts or {}
        fa = hosts.get("false_alerts_per_hour")
        return " & ".join([name, th, pct(r.get("precision")), pct(r.get("recall")), pct(r.get("benign_fpr"), 2),
                           PENDING if fa is None else f"{fa:,.0f}".replace(",", "{,}")]) + r" \\"

    rows = [row("Classifier alone" + mark, "--", detection(e["classifier"]), e["classifier_only_hosts"])]
    for key, name in [("proposal", "Proposal rule"), ("gated", "Gated rule"),
                      ("cautious", "Cautious rule (default)"), ("override_benign", "Full override")]:
        for th in ("fpr_0.01", "fpr_0.05"):
            r = e["decision"].get(f"{th}/{key}")
            rows.append(row(name + (mark if r else ""), "$\\tau_{%d\\%%}$" % round(100 * float(th[4:])), r,
                            (r or {}).get("hosts")))
    return "\n".join([r"\begin{tabular}{llcccc}", r"\toprule",
                      r"Rule & Threshold & Precision (\%) & Recall (\%) & Benign FPR (\%) & False host alerts/h \\",
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def heldout_table(runs):
    rows = []
    for key, name in FAMILIES:
        e = load(runs / "eval" / f"wo_{key}" / "report.json") or {}
        c, alone, flows = e.get("classifier"), None, None
        if c:
            i = [c["confusion_labels"].index(k) for k in e["held_out_classes"] if k in c["confusion_labels"]]
            flows = sum(sum(c["confusion"][j]) for j in i)
            alone = 1 - sum(c["confusion"][j][0] for j in i) / max(flows, 1)
        for th in ("fpr_0.01", "fpr_0.05"):
            rule = {k: (e.get("decision", {}).get(f"{th}/{k}") or {}) for k in
                    ("proposal", "gated", "cautious", "override_benign")}
            last = th == "fpr_0.05"
            rows.append(" & ".join(["" if last else name, "" if last else PENDING if flows is None else integer(flows),
                                    "$\\tau_{%d\\%%}$" % round(100 * float(th[4:])), "" if last else pct(alone),
                                    *[pct((rule[k].get("held_out") or {}).get("detected")) for k in rule],
                                    *[pct(rule[k].get("benign_fpr"), 2) for k in ("gated", "cautious")]]) + r" \\")
    return "\n".join([r"\begin{tabular}{lrcccccccc}", r"\toprule",
                      r" & & & \multicolumn{5}{c}{Held-out flows flagged (\%)} & \multicolumn{2}{c}{Benign FPR (\%)} \\",
                      r"\cmidrule(lr){4-8}\cmidrule(lr){9-10}",
                      r"Held-out family & Flows & $\tau$ & Classifier & Proposal & Gated & Cautious & Override & Gated & "
                      r"Cautious \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def efficiency_table(runs):
    res = {}
    for f in sorted(runs.glob("e5*.json")):
        for r in load(f):
            res.setdefault(r["kind"], r)
    rows = []
    for kind, name in [("flow_transformer", "Per-flow Transformer"), ("bilstm", "BiLSTM"), ("tgt", "TGT"),
                       ("cvae", "Conditional VAE")]:
        r = res.get(kind)
        rows.append(" & ".join([name, *([integer(r["parameters"]), f"{r['ms_per_window']:.1f}",
                                         integer(round(r["flows_per_second"])), f"{r['peak_memory_mb']:,.0f}"
                                         .replace(",", "{,}")] if r else [PENDING] * 4)]) + r" \\")
    return "\n".join([r"\begin{tabular}{lrrrr}", r"\toprule",
                      r"Model & Parameters & ms/window & Flows/s & Peak memory (MB) \\", r"\midrule", *rows,
                      r"\bottomrule", r"\end{tabular}"])


def numbers(runs, first):
    """Macros for the numbers quoted in the text, so text and tables cannot disagree."""
    m, e, old = tgt_source(runs, first)
    d, h = detection(e["classifier"]), e["classifier_only_hosts"]
    val = load((first if old else runs) / "tgt/metrics_val.json")
    f = m["per_class"]
    values = {"TGTMacroF": num(m["macro_f1"]), "TGTValMacroF": num(val["macro_f1"]), "TGTAcc": pct(m["accuracy"]),
              "TGTFamF": num(e["classifier_family"]["macro_f1"]), "TGTBinF": num(m["binary_f1"]),
              "TGTPrec": pct(d["precision"]), "TGTRec": pct(d["recall"]), "TGTFpr": pct(d["benign_fpr"], 2),
              "TGTFalseAlerts": f"{h['false_alerts_per_hour']:.0f}",
              "TGTInfilF": num(f["Infilteration"]["f1"]), "TGTInfilPrec": num(f["Infilteration"]["precision"])}
    note = (r"$^\dagger$ First Colab run, with the VAE as it was before the selection fix; to be replaced by the "
            r"final run.") if old else ""
    return "\n".join([f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in values.items()]
                     + [f"\\newcommand{{\\runnote}}{{{note}}}"])


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Generate the report tables")
    ap.add_argument("--runs", type=Path, default=here.parent / "runs")
    ap.add_argument("--first-run", type=Path, default=here.parent / "runs/old_e1_before_vae_fix")
    a = ap.parse_args()
    out = here / "tables"
    out.mkdir(exist_ok=True)
    tables = {"comparison": comparison_table(a.runs, a.first_run), "per_class": per_class_table(a.runs, a.first_run),
              "vae": vae_table(a.runs, a.first_run), "gate": gate_table(a.runs, a.first_run),
              "heldout": heldout_table(a.runs), "efficiency": efficiency_table(a.runs),
              "numbers": numbers(a.runs, a.first_run)}
    for name, tex in tables.items():
        (out / f"{name}.tex").write_text("% Generated by report/make_tables.py, do not edit\n" + tex + "\n",
                                         encoding="utf-8")
        print(f"{name}: {tex.count(PENDING)} pending values")


if __name__ == "__main__":
    main()
