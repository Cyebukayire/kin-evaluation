"""Shared figure style for the paper (ACL two-column). Import it in any plotting script.

    from paper_style import paper_figure, save_pdf
    fig, ax = paper_figure("column")          # or "page" for a figure spanning both columns
    ax.bar(...)
    save_pdf(fig, "a1_bins_kin")              # -> results/figures/a1_bins_kin.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / "results" / "figures"

# ACL layout: one column is 7.7 cm wide (3.03 in), the full text width 16 cm (6.3 in).
WIDTHS = {"column": 3.03, "page": 6.3}

INK = "#182131"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],  # first one installed is used
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,   # embed fonts as TrueType: required by ACL's PDF checks, and keeps text selectable
    "ps.fonttype": 42,
})


def paper_figure(width="column", height=None, nrows=1, ncols=1, **kwargs):
    """A figure already at its printed size, so 8 pt text in the figure is 8 pt in the paper."""
    w = WIDTHS.get(width, width)            # "column", "page", or a number in inches
    h = height or w * 0.62 * nrows / ncols  # pleasant default aspect
    return plt.subplots(nrows, ncols, figsize=(w, h), **kwargs)


def save_pdf(fig, name, also_png=True):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    if also_png:                             # handy for quick viewing and slides
        fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote results/figures/{name}.pdf")

    INK = "#182131"
MODEL_COLORS = {                      # fixed: a model keeps its color in every figure
    "gemma2-27b": "#32245b",
    "qwen38-27b": "#af7875",
    "gptoss-20b": "#cea3ff",
    "gptoss-120b": "#f9dab9",
    "gemma4-31b": "#182131",          # only if Gemma 4 is shown; keep it away from Gemma 2 in the order
}
PALETTE = ["#32245b", "#af7875", "#cea3ff", "#f9dab9"]   # validated order for anything that isn't a model

plt.rcParams.update({
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    "patch.edgecolor": INK, "patch.linewidth": 0.5, "patch.force_edgecolor": True,  # thin outline on every bar
})