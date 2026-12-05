"""Main-text figure for Analysis 1 (Kinyarwanda, nochat): the three properties that matter.

  (a) AfriMMLU: correct option length   (the length bias; pairs with the length-bias table)
  (b) AfriMGSM: problem length          (hurts every model)
  (c) AfriMGSM: tokens per word         (each model's own tokenizer; tertiles per model)

Reads results/analysis/a1_bins_kin.csv (written by a1_right_vs_wrong.py); no recomputation.
Writes results/figures/a1_main_kin.pdf/.png.

    python analysis/a1_main_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BINS = ROOT / "results" / "analysis" / "a1_bins_kin.csv"
FIG = ROOT / "results" / "figures"
NAMES = {"gemma2-27b": "Gemma 2", "qwen38-27b": "Qwen 3.8",
         "gptoss-20b": "gpt-oss-20b", "gptoss-120b": "gpt-oss-120b"}
PANELS = [("afrimmlu", "correct option length", "(a) AfriMMLU: correct option length"),
          ("afrimgsm", "question length", "(b) AfriMGSM: problem length"),
          ("afrimgsm", "tokens per word", "(c) AfriMGSM: tokens per word")]
ORDER = {"low": 0, "mid": 1, "high": 2}

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from paper_style import INK, MODEL_COLORS, save_pdf  # importing also applies the paper rcParams
except ImportError:
    INK = "#182131"
    MODEL_COLORS = {"gemma2-27b": "#32245b", "qwen38-27b": "#af7875", "gptoss-20b": "#cea3ff",
                    "gptoss-120b": "#f9dab9"}

    def save_pdf(fig, name):
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
        print(f"wrote results/figures/{name}.pdf")


def short_label(b: str) -> str:
    """'low (≤10)' -> 'low\n≤10'; 'low (own tertile)' -> 'low'."""
    word, _, rest = b.partition(" (")
    rest = rest.rstrip(")")
    return word if (not rest or "tertile" in rest) else f"{word}\n{rest}"


def main() -> None:
    d = pd.read_csv(BINS)
    models = [m for m in NAMES if m in set(d.model)]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.0), sharey=False)
    width = 0.8 / len(models)
    for ax, (task, prop, title) in zip(axes, PANELS):
        sub = d[(d.task == task) & (d.property == prop)].copy()
        sub["order"] = sub.bin.str.split().str[0].map(ORDER)
        sub = sub.sort_values("order")
        labels = None
        for i, m in enumerate(models):
            s = sub[sub.model == m]
            x = s.order.to_numpy() + (i - (len(models) - 1) / 2) * width
            ax.bar(x, s.accuracy, width, color=MODEL_COLORS[m], edgecolor=INK, linewidth=0.4,
                   label=NAMES[m])
            ax.errorbar(x, s.accuracy, yerr=[s.accuracy - s.ci_low, s.ci_high - s.accuracy],
                        fmt="none", ecolor=INK, elinewidth=0.5, capsize=0)
            labels = labels or [short_label(b) for b in s.bin]
        ax.set_xticks(range(3), labels, fontsize=6)
        ax.set_title(title, fontsize=7, loc="left")
        ax.set_ylim(0, 10 * np.ceil(sub.ci_high.max() / 10))
        ax.spines[["top", "right"]].set_visible(False)
        if task == "afrimmlu":
            ax.axhline(25, color=INK, linestyle=(0, (3, 3)), linewidth=0.6)
    axes[0].set_ylabel("Accuracy (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(models), frameon=False,
               bbox_to_anchor=(0.5, 1.08), fontsize=7)
    fig.tight_layout(w_pad=1.0)
    save_pdf(fig, "a1_main_kin")


if __name__ == "__main__":
    main()