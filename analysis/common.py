"""Paths and plot style shared by the analysis scripts. Run every script from the repository root."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = "results"
OUT = os.path.join("analysis", "out")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

INPUTS = {
    "de": os.path.join(RES, "eval", "snd.csv"),            # DE runs (method de)
    "ldbd": os.path.join(RES, "eval2", "snd.csv"),         # LD (ld_b20) and BD (bd_noev) runs
    "history": os.path.join(RES, "eval2", "history.csv"),  # per-iteration history of LD and BD
    "tune": os.path.join(RES, "tune", "snd.csv"),
    "learn": os.path.join(RES, "learn", "snd.csv"),
    "bundling": os.path.join(RES, "learn", "bundling.csv"),
    "idsr_base": os.path.join(RES, "idsr", "idsr_base.csv"),
    "idsr_stressed": os.path.join(RES, "idsr", "idsr_stressed.csv"),
}
METHOD = {"de": "DE", "ld_b20": "LD", "bd_noev": "BD"}

INK, QUIET, GRID = "#222222", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": QUIET,
                     "axes.labelcolor": INK, "xtick.color": QUIET, "ytick.color": QUIET})


def config_of(name: str) -> str:
    return "stressed" if "cv0.8" in name else "base"


def seed_of(name: str) -> int:
    return int(name.split("seed")[-1])


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
