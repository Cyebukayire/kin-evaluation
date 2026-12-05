"""Analysis 2: model vs model, built on Analysis 1 (Kinyarwanda, nochat).

Analysis 1 found that answer length separates right from wrong: on AfriMMLU, gpt-oss (strongly) and Qwen
(moderately) pick the shortest option and fail when the correct option is long, while Gemma 2 does not; on
AfriMGSM, longer and more fragmented (tokens per word) problems are harder. This script asks whether those same
properties explain *where one model beats another*.

Two views of "model A beats model B", both from results/analysis/question_features_kin.csv:

  1. Unique robust wins: A is right under all 5 prompts, every other model wrong under all 5 (strict, few).
  2. Pairwise reliable wins: A right under >= 4 of 5 prompts, B right under <= 1 of 5 (more questions, so testable).

For each set of won questions, the properties Analysis 1 flagged are compared with all questions of the task.
A permutation test (random question sets of the same size, 10,000 draws, seed 0) gives the p-value.

Connection to the length finding (AfriMMLU): for every pair, the share of A's wins whose correct option is the
longest (vs the base rate), and how often the *losing* model picked the shortest option on those questions.

Writes results/analysis/a2_unique_wins_kin.csv, a2_pairwise_kin.csv, a2_length_link_kin.csv and
results/figures/a2_length_link_kin.pdf/.png.

    python analysis/a2_model_vs_model.py
"""
from __future__ import annotations

import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "analysis" / "question_features_kin.csv"
OUT = ROOT / "results" / "analysis"
FIG = ROOT / "results" / "figures"
NAMES = {"gemma2-27b": "Gemma 2", "gemma4-31b": "Gemma 4", "qwen38-27b": "Qwen 3.8",
         "gptoss-20b": "gpt-oss-20b", "gptoss-120b": "gpt-oss-120b"}
ORDER = list(NAMES)
N_PERM = 10_000
RNG = np.random.default_rng(0)

# properties Analysis 1 flagged; "per_model" ones are read for the model named in the column prefix
PROPS = {
    "afrimmlu": {"correct option length (words)": "gold_opt_words",
                 "correct option is longest": "gold_is_longest",
                 "correct option is shortest": "gold_is_shortest",
                 "question length (words)": "q_words",
                 "negation": "negation"},
    "afrimgsm": {"problem length (words)": "q_words",
                 "numbers in problem": "q_numbers"},
}
PER_MODEL = {"afrimgsm": {"tokens per word (losing model)": "q_tokens_per_word"},
             "afrimmlu": {"losing model picked shortest (share of prompts)": "chose_shortest_k_of_5"}}


def perm_p(values: np.ndarray, mask: np.ndarray) -> float:
    """Two-sided permutation p-value for the mean of values[mask] vs random sets of the same size."""
    k = int(mask.sum())
    if k == 0 or k == len(values):
        return float("nan")
    observed = values[mask].mean() - values.mean()
    draws = np.array([values[RNG.choice(len(values), k, replace=False)].mean() for _ in range(N_PERM)]) - values.mean()
    return float((np.sum(np.abs(draws) >= abs(observed)) + 1) / (N_PERM + 1))


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error control)."""
    order = np.argsort(p)
    adj = np.empty_like(p, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = round(running, 4)
    return adj


def wide(df: pd.DataFrame, task: str) -> pd.DataFrame:
    d = df[df.task == task]
    w = d.pivot(index="doc_id", columns="model", values="k_of_5")
    w.columns = [f"k::{c}" for c in w.columns]
    common = d.drop_duplicates("doc_id").set_index("doc_id")
    for col in set(PROPS[task].values()) | {"subject"}:
        if col in common:
            w[col] = common[col]
    for col in PER_MODEL[task].values():
        p = d.pivot(index="doc_id", columns="model", values=col)
        for m in p.columns:
            w[f"{col}::{m}"] = p[m]
    return w


def describe(w: pd.DataFrame, task: str, mask: np.ndarray, loser: str | None) -> list[dict]:
    rows = []
    for name, col in PROPS[task].items():
        if col not in w or w[col].isna().all():
            continue
        v = w[col].astype(float).to_numpy()
        rows.append({"property": name, "mean_in_wins": round(float(np.nanmean(v[mask])), 3) if mask.any() else None,
                     "mean_all": round(float(np.nanmean(v)), 3), "p_value": round(perm_p(v, mask), 4)})
    if loser:
        for name, col in PER_MODEL[task].items():
            c = f"{col}::{loser}"
            if c not in w:
                continue
            v = w[c].astype(float).to_numpy()
            if col == "chose_shortest_k_of_5":
                v = v / 5
            rows.append({"property": name, "mean_in_wins": round(float(np.nanmean(v[mask])), 3) if mask.any() else None,
                         "mean_all": round(float(np.nanmean(v)), 3), "p_value": round(perm_p(v, mask), 4)})
    return rows


def main() -> None:
    df = pd.read_csv(TABLE)
    models = [m for m in ORDER if m in set(df.model)]
    unique_rows, pair_rows, link_rows = [], [], []
    for task in ("afrimmlu", "afrimgsm"):
        w = wide(df, task)
        k = {m: w[f"k::{m}"].to_numpy() for m in models}
        # 1. unique robust wins
        for a in models:
            mask = (k[a] == 5) & np.all([k[b] == 0 for b in models if b != a], axis=0)
            base = {"task": task, "model": a, "n_wins": int(mask.sum()), "n_questions": len(w)}
            if mask.sum() == 0:
                unique_rows.append(base | {"property": "", "mean_in_wins": None, "mean_all": None, "p_value": None})
            for r in describe(w, task, mask, None):
                unique_rows.append(base | r)
        # 2. pairwise reliable wins
        for a, b in permutations(models, 2):
            mask = (k[a] >= 4) & (k[b] <= 1)
            base = {"task": task, "winner": a, "loser": b, "n_wins": int(mask.sum()), "n_questions": len(w)}
            for r in describe(w, task, mask, b):
                pair_rows.append(base | r)
            if task == "afrimmlu" and mask.any():
                longest = w["gold_is_longest"].to_numpy().astype(float)
                lshort = w[f"chose_shortest_k_of_5::{b}"].to_numpy()
                link_rows.append({"winner": a, "loser": b, "n_wins": int(mask.sum()),
                                  "pct_wins_correct_longest": round(100 * longest[mask].mean(), 1),
                                  "pct_all_correct_longest": round(100 * longest.mean(), 1),
                                  "p_value": round(perm_p(longest, mask), 4),
                                  "pct_wins_loser_picked_shortest_4of5": round(100 * (lshort[mask] >= 4).mean(), 1),
                                  "pct_all_loser_picked_shortest_4of5": round(100 * (lshort >= 4).mean(), 1)})
    link_df = pd.DataFrame(link_rows)
    if not link_df.empty:  # Holm correction over the AfriMMLU pairs (12 tests for 4 models)
        link_df.insert(link_df.columns.get_loc("p_value") + 1, "p_holm", holm(link_df.p_value.to_numpy()))
        link_rows = link_df.to_dict("records")
    for name, rows in [("a2_unique_wins_kin.csv", unique_rows), ("a2_pairwise_kin.csv", pair_rows),
                       ("a2_length_link_kin.csv", link_rows)]:
        pd.DataFrame(rows).to_csv(OUT / name, index=False)
        print(f"wrote results/analysis/{name}")
    figure(pd.DataFrame(link_rows))


def figure(link: pd.DataFrame) -> None:
    if link.empty:
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from paper_style import INK, MODEL_COLORS, paper_figure, save_pdf
    except ImportError:  # fall back to plain matplotlib if paper_style.py is not in analysis/
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        INK, MODEL_COLORS = "#182131", {}

        def paper_figure(width="page", height=None, **kw):
            return plt.subplots(figsize=(6.3, height or 2.6), **kw)

        def save_pdf(fig, name, also_png=True):
            FIG.mkdir(parents=True, exist_ok=True)
            fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
            fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
            print(f"wrote results/figures/{name}.pdf")
    link = link[link.n_wins >= 5].copy()
    link["label"] = [f"{NAMES[a]}\nover {NAMES[b]}" for a, b in zip(link.winner, link.loser)]
    link = link.sort_values("pct_wins_correct_longest", ascending=False)
    fig, ax = paper_figure("page", height=2.6)
    x = np.arange(len(link))
    ax.bar(x, link.pct_wins_correct_longest, color=[MODEL_COLORS.get(m, "#32245b") for m in link.winner])
    base = float(link.pct_all_correct_longest.iloc[0])
    ax.axhline(base, color=INK, linestyle=(0, (3, 3)), linewidth=0.8)
    ax.text(len(link) - 0.5, 95, f"dashed line: all questions ({base:.0f}%)", ha="right", va="top", fontsize=7, color=INK)
    for xi, (_, r) in zip(x, link.iterrows()):
        ax.text(xi, r.pct_wins_correct_longest + 1.5, f"n={r.n_wins}", ha="center", fontsize=6, color=INK)
    ax.set_xticks(x, link.label, fontsize=6)
    ax.set_ylabel("Wins where the correct\noption is the longest (%)")
    ax.set_ylim(0, 100)
    save_pdf(fig, "a2_length_link_kin")


if __name__ == "__main__":
    main()