"""Draw the two diagrams of the report as vector PDFs (report/images/pipeline.pdf and tgt.pdf).

They are drawn here and not with TikZ because loading TikZ makes the report too slow to compile on a free Overleaf plan.

Usage (from the repository root):
    python report/make_figures.py
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

matplotlib.use("pdf")
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "pdf.fonttype": 42,
                     "axes.formatter.use_mathtext": True})
OUT = Path(__file__).resolve().parent / "images"
PLAIN, MODEL = "white", "#e6ecf7"


def box(ax, x, y, w, h, text, fill=PLAIN):
    """Rounded box centred on (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fill, ec="black", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=9, linespacing=1.25)


def arrow(ax, *points):
    """Line through the points, with an arrow head at the last one."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color="black", lw=0.9, solid_joinstyle="miter")
    ax.annotate("", points[-1], points[-2], arrowprops={"arrowstyle": "-|>", "lw": 0.9, "fc": "black",
                                                       "shrinkA": 0, "shrinkB": 0, "mutation_scale": 9})


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def pipeline():
    fig, ax = canvas(7.2, 1.6)
    mid, up, down = 0.8, 1.27, 0.33
    box(ax, 0.48, mid, 0.86, 0.5, "NetFlow\nrecords")
    box(ax, 1.62, mid, 1.06, 0.62, "Cleaning,\ntemporal split,\nscaling")
    box(ax, 2.78, mid, 0.9, 0.5, "60 s window\ngraphs")
    box(ax, 4.12, up, 1.3, 0.5, "Temporal Graph\nTransformer", MODEL)
    box(ax, 4.12, down, 1.3, 0.5, "Conditional VAE\n(benign only)", MODEL)
    box(ax, 5.32, mid, 0.74, 0.5, "Decision\ngate")
    box(ax, 6.49, mid, 1.2, 0.62, "Verdict per flow,\nhost alerts,\ndashboard, API")
    arrow(ax, (0.91, mid), (1.09, mid))
    arrow(ax, (2.15, mid), (2.33, mid))
    arrow(ax, (2.78, 1.05), (2.78, up), (3.47, up))
    arrow(ax, (2.78, 0.55), (2.78, down), (3.47, down))
    arrow(ax, (4.77, up), (5.32, up), (5.32, 1.05))
    arrow(ax, (4.77, down), (5.32, down), (5.32, 0.55))
    arrow(ax, (5.69, mid), (5.89, mid))
    ax.text(5.05, up + 0.05, "$p$", ha="center", va="bottom", fontsize=10)
    ax.text(5.05, down - 0.05, "$s$", ha="center", va="top", fontsize=10)
    fig.savefig(OUT / "pipeline.pdf")


def tgt():
    fig, ax = canvas(7.2, 1.45)
    mid, h = 0.62, 0.5
    steps = [(0.6, 1.0, "Flow and host\nembeddings", PLAIN), (1.88, 1.16, "Edge-gated\nmessage passing", MODEL),
             (3.14, 0.98, "Attention\nover hosts", MODEL), (4.3, 0.9, "Window\nembedding", PLAIN),
             (5.5, 1.1, "Causal attention\nover windows", MODEL), (6.72, 0.84, "Flow\nclassifier", PLAIN)]
    for x, w, text, fill in steps:
        box(ax, x, mid, w, h, text, fill)
    for (x1, w1, *_), (x2, w2, *_) in zip(steps, steps[1:]):
        arrow(ax, (x1 + w1 / 2, mid), (x2 - w2 / 2, mid))
    for x0, x1, label in [(1.22, 3.71, r"$\times\,2$"), (4.87, 6.13, r"$\times\,4$")]:
        ax.add_patch(FancyBboxPatch((x0, mid - 0.34), x1 - x0, 0.68, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="none", ec="black", lw=0.7, ls=(0, (4, 3))))
        ax.text((x0 + x1) / 2, mid - 0.38, label, ha="center", va="top", fontsize=9)
    arrow(ax, (2.46, mid + 0.34), (2.46, 1.2), (6.72, 1.2), (6.72, mid + h / 2))
    ax.text(4.6, 1.23, "flow, source and destination embeddings", ha="center", va="bottom", fontsize=9)
    fig.savefig(OUT / "tgt.pdf")


if __name__ == "__main__":
    pipeline()
    tgt()
    print("wrote", OUT / "pipeline.pdf", "and", OUT / "tgt.pdf")
