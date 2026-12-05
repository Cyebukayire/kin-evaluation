"""Analysis 1: what separates right from wrong answers, per model (Kinyarwanda, nochat).

Reads results/analysis/question_features_kin.csv (from question_features.py). For each model and task:

  1. Accuracy by bins of each property (mean over the 5 prompts), with a 95% bootstrap interval over questions.
  2. One binomial regression per model and task (outcome: right under k of 5 prompts), so each property is
     judged with the others held fixed. AfriMMLU also controls for subject, since subjects differ in length
     and difficulty (subjects themselves are Analysis 3).
  3. AfriMMLU length bias: how often the model picks the shortest / longest option, against how often the
     correct option is the shortest / longest. Our scoring uses the raw likelihood of each option's text,
     which can favour short options.
  4. AfriMGSM: answer length of right vs wrong answers.

Writes to results/analysis/: a1_bins_kin.csv, a1_regression_kin.csv, a1_length_bias_kin.csv,
a1_mgsm_answer_length_kin.csv, and results/figures/a1_bins_kin.png.

    python analysis/a1_right_vs_wrong.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "analysis" / "question_features_kin.csv"
OUT = ROOT / "results" / "analysis"
FIG = ROOT / "results" / "figures"
NAMES = {"gemma2-27b": "Gemma 2 27B", "gemma4-31b": "Gemma 4 31B", "qwen38-27b": "Qwen 3.8 27B",
         "gptoss-20b": "gpt-oss-20b", "gptoss-120b": "gpt-oss-120b"}
ORDER = [m for m in NAMES]
RNG = np.random.default_rng(0)

# property -> (column, kind). "tertile" = split at the 33rd/67th percentile of that column's values.
FEATURES = {
    "afrimmlu": {
        "question length": ("q_words", "tertile"),
        "negation": ("negation", "binary"),
        "numbers in question/options": ("has_numbers", "binary"),
        "correct option length": ("gold_opt_words", "tertile"),
        "affixes per word": ("affixes_per_word", "tertile"),
        "tokens per word": ("q_tokens_per_word", "tertile_per_model"),
    },
    "afrimgsm": {
        "question length": ("q_words", "tertile"),
        "numbers in problem": ("q_numbers", "tertile"),
        "tokens per word": ("q_tokens_per_word", "tertile_per_model"),
    },
}


def boot_ci(values: np.ndarray, n: int = 2000) -> tuple[float, float]:
    if len(values) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def tertiles(s: pd.Series, show_cuts: bool = True) -> pd.Series:
    q1, q2 = s.quantile([1 / 3, 2 / 3])
    if show_cuts:
        names = (f"low (≤{q1:.2g})", f"mid (≤{q2:.2g})", f"high (>{q2:.2g})")
    else:  # cut points differ per model (own tokenizer), so the shared label must not carry them
        names = ("low (own tertile)", "mid (own tertile)", "high (own tertile)")
    lab = pd.Series(np.where(s <= q1, names[0], np.where(s <= q2, names[1], names[2])), index=s.index)
    return lab.where(s.notna())


def add_bins(df: pd.DataFrame, task: str) -> pd.DataFrame:
    df = df.copy()
    if task == "afrimmlu":
        df["has_numbers"] = ((df["q_numbers"] + df["opt_numbers"]) > 0).astype(int)
    for name, (col, kind) in FEATURES[task].items():
        if kind == "binary":
            df[f"bin::{name}"] = df[col].map({1: "yes", 0: "no"})
        elif kind == "tertile":
            base = df.drop_duplicates("doc_id").set_index("doc_id")[col]   # cut points from the questions, not rows
            cuts = tertiles(base)
            df[f"bin::{name}"] = df["doc_id"].map(cuts)
        else:  # tertile_per_model: each model's own tokenizer
            df[f"bin::{name}"] = df.groupby("model")[col].transform(lambda s: tertiles(s, show_cuts=False))
    return df


def bins_table(df: pd.DataFrame, task: str) -> list[dict]:
    rows = []
    for name in FEATURES[task]:
        col = f"bin::{name}"
        for (model, b), g in df.dropna(subset=[col]).groupby(["model", col]):
            lo, hi = boot_ci(g["mean_correct"].to_numpy())
            rows.append({"task": task, "model": model, "property": name, "bin": b, "n_questions": len(g),
                         "accuracy": round(100 * g["mean_correct"].mean(), 1),
                         "ci_low": round(100 * lo, 1), "ci_high": round(100 * hi, 1)})
    return rows


def regression(df: pd.DataFrame, task: str) -> list[dict]:
    rows = []
    preds = [c for c, _ in FEATURES[task].values()]
    for model, g in df.groupby("model"):
        X = g[preds].astype(float)
        keep = X.notna().all(axis=1)
        X, g = X[keep], g[keep]
        cont = [c for c in preds if X[c].nunique() > 2]
        X[cont] = (X[cont] - X[cont].mean()) / X[cont].std(ddof=0)   # per 1 SD, so effects are comparable
        if task == "afrimmlu":
            X = X.join(pd.get_dummies(g["subject"], prefix="subj", drop_first=True, dtype=float))
        X = sm.add_constant(X, has_constant="add")
        y = np.column_stack([g["k_of_5"], 5 - g["k_of_5"]])
        try:
            res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
        except Exception as e:  # noqa: BLE001
            print(f"  regression failed for {model} {task}: {e}")
            continue
        ci = res.conf_int()
        for name, (col, kind) in FEATURES[task].items():
            rows.append({"task": task, "model": model, "property": name,
                         "unit": "per 1 SD" if col in cont else "yes vs no",
                         "odds_ratio": round(float(np.exp(res.params[col])), 3),
                         "or_ci_low": round(float(np.exp(ci.loc[col, 0])), 3),
                         "or_ci_high": round(float(np.exp(ci.loc[col, 1])), 3),
                         "p_value": round(float(res.pvalues[col]), 4), "n_questions": int(len(g)),
                         "controls": "subject" if task == "afrimmlu" else ""})
    return rows


def length_bias(df: pd.DataFrame) -> list[dict]:
    rows = []
    for model, g in df.groupby("model"):
        rows.append({"model": model,
                     "chose_shortest_pct": round(100 * g["chose_shortest_k_of_5"].sum() / (5 * len(g)), 1),
                     "gold_is_shortest_pct": round(100 * g["gold_is_shortest"].mean(), 1),
                     "chose_longest_pct": round(100 * g["chose_longest_k_of_5"].sum() / (5 * len(g)), 1),
                     "gold_is_longest_pct": round(100 * g["gold_is_longest"].mean(), 1),
                     "accuracy_when_gold_shortest": round(100 * g.loc[g.gold_is_shortest == 1, "mean_correct"].mean(), 1),
                     "accuracy_when_gold_longest": round(100 * g.loc[g.gold_is_longest == 1, "mean_correct"].mean(), 1)})
    return rows


def mgsm_answer_length(df: pd.DataFrame) -> list[dict]:
    rows = []
    for model, g in df.groupby("model"):
        right, wrong = g[g.k_of_5 >= 3], g[g.k_of_5 <= 2]
        rows.append({"model": model, "n_mostly_right": len(right), "n_mostly_wrong": len(wrong),
                     "answer_words_right_median": float(right["answer_words_mean"].median()) if len(right) else None,
                     "answer_words_wrong_median": float(wrong["answer_words_mean"].median()) if len(wrong) else None})
    return rows


def figure(bins: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    panels = [(t, p) for t in FEATURES for p in FEATURES[t]]
    models = [m for m in ORDER if m in set(bins["model"])]
    cols = 3
    rows_n = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 2.9 * rows_n), squeeze=False)
    for ax, (task, prop) in zip(axes.flat, panels):
        sub = bins[(bins.task == task) & (bins.property == prop)]
        order = sorted(sub["bin"].unique(), key=lambda b: (["no", "yes", "low", "mid", "high"].index(b.split(" ")[0])
                                                         if b.split(" ")[0] in ["no", "yes", "low", "mid", "high"] else 9))
        w = 0.8 / max(1, len(models))
        for j, m in enumerate(models):
            s = sub[sub.model == m].set_index("bin").reindex(order)
            x = np.arange(len(order)) + (j - (len(models) - 1) / 2) * w
            ax.bar(x, s["accuracy"], width=w - 0.02, color=colors[j % len(colors)], label=NAMES.get(m, m))
            ax.errorbar(x, s["accuracy"], yerr=[s["accuracy"] - s["ci_low"], s["ci_high"] - s["accuracy"]],
                        fmt="none", ecolor="#52514e", elinewidth=0.8, capsize=0)
        ax.set_xticks(range(len(order)), [o.replace(" (", "\n(") for o in order], fontsize=7)
        ax.set_title(f"{'AfriMMLU' if task == 'afrimmlu' else 'AfriMGSM'}: {prop}", fontsize=9, loc="left")
        ax.set_ylim(0, 100 if task == "afrimgsm" else 70)
        if task == "afrimmlu":
            ax.axhline(25, color="#b9b8b3", linewidth=0.8, linestyle=(0, (3, 3)))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(models), fontsize=8, frameon=False)
    fig.supylabel("Accuracy (%), mean of 5 prompts", fontsize=8)
    fig.suptitle("Kinyarwanda accuracy by question property (95% bootstrap intervals; dashed: AfriMMLU chance)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"a1_bins_kin.{ext}", dpi=300, bbox_inches="tight")
    print("wrote results/figures/a1_bins_kin.png/.svg")


def main() -> None:
    df = pd.read_csv(TABLE)
    bins, reg = [], []
    for task in FEATURES:
        d = add_bins(df[df.task == task], task)
        bins += bins_table(d, task)
        reg += regression(d, task)
    bins = pd.DataFrame(bins)
    for name, rows in [("a1_bins_kin.csv", bins), ("a1_regression_kin.csv", pd.DataFrame(reg)),
                       ("a1_length_bias_kin.csv", pd.DataFrame(length_bias(df[df.task == "afrimmlu"]))),
                       ("a1_mgsm_answer_length_kin.csv", pd.DataFrame(mgsm_answer_length(df[df.task == "afrimgsm"])))]:
        rows.to_csv(OUT / name, index=False)
        print(f"wrote results/analysis/{name}")
    figure(bins)


if __name__ == "__main__":
    main()