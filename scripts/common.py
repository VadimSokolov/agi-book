import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Pagella", "Palatino", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "lines.linewidth": 1.8,
    "axes.prop_cycle": matplotlib.cycler(color=C),
    "axes.unicode_minus": True,
    "figure.dpi": 150,
})

OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(2026)


def fig(w=5.4, h=3.3, nrows=1, ncols=1, **kw):
    return plt.subplots(nrows, ncols, figsize=(w, h), **kw)


def save(f, name):
    f.tight_layout()
    f.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(f)
    print("saved", name)


def heat(ax, M, cmap="viridis", **kw):
    im = ax.imshow(M, cmap=cmap, origin="lower", aspect="auto", **kw)
    ax.grid(False)
    return im
