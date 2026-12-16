"""Every result we have, computed from the sample logs (no number typed by hand), as CSV, heatmaps and LaTeX.

Walks results/raw/**/samples_*.jsonl(.gz) (skips smoke runs). Path layout:
    results/raw/<setting...>/<model>/<format>/<hf_model_dir>/samples_<task>_prompt_<k>_<timestamp>.jsonl.gz
    setting = baseline | baseline/rerun-... | rerun-... | rag/<retriever-k...> | rag/rerun-.../<...>
    format  = nochat | chat | nochat_eng | chat_eng
AfriMMLU is scored by `acc`; AfriMGSM by `exact_match` of the flexible-extract filter (IrokoBench's score).
If a folder holds several logs for the same prompt, the newest is used (and counted in `n_logs`).

Outputs
  results/analysis/all_results_long.csv     one row per setting x model x format x task x prompt
  results/analysis/all_results_summary.csv  best and mean (SD) over the 5 prompts
  results/figures/heatmap_baselines.pdf     no retrieval: models x (task, language, nochat/chat); colour = accuracy
  results/figures/heatmap_retrieval.pdf     AfriMMLU kin: models/format x retrieval (k=1 only); colour = change vs none
  results/tables/all_baselines.tex, results/tables/all_retrieval.tex

    python analysis/all_results.py              # light: reads ~a few hundred small files
    python analysis/all_results.py --stat best  # colour/print the best prompt instead of the mean
    python analysis/all_results.py --appendix   # every retrieval setting (k=3, no math, tags): *_retrieval_all.*
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "analysis"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"

MODEL_NAMES = {"gemma2-27b": "Gemma 2 27B", "gemma4-31b": "Gemma 4 31B", "qwen38-27b": "Qwen 3.8 27B",
               "gptoss-20b": "gpt-oss-20b", "gptoss-120b": "gpt-oss-120b"}
FNAME = re.compile(r"samples_(?P<task>.+)_prompt_(?P<k>\d+)_(?P<ts>[^/]+?)\.jsonl(\.gz)?$")


def pretty(setting: str) -> str:
    """bm25-k1 -> BM25 k=1; kinyacolbert-wkin-k1-skip-elementary_mathematics -> KinyaColBERT (W-Kin) k=1, no math."""
    t = setting
    name = ("KinyaColBERT (W-Kin)" if t.startswith("kinyacolbert-wkin") else "KinyaColBERT (agri.)"
            if t.startswith("kinyacolbert") else "BM25" if t.startswith("bm25") else t)
    m = re.search(r"-k(\d+)", t)
    out = name + (f" k={m.group(1)}" if m else "")
    if "skip" in t:
        out += ", no math"
    tag = re.sub(r"^.*?-k\d+(-skip-[^-]+)?-?", "", t)
    return out + (f", {tag}" if tag else "")


def open_any(p: Path):
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")


def score_file(p: Path) -> tuple[int, float]:
    right, n = 0, 0
    with open_any(p) as f:
        for line in f:
            s = json.loads(line)
            flt = s.get("filter")
            if "exact_match" in s and flt not in (None, "flexible-extract"):
                continue                         # AfriMGSM: keep IrokoBench's flexible-extract score only
            v = s.get("acc", s.get("exact_match"))
            if v is None:
                continue
            right += float(v) > 0
            n += 1
    return n, 100.0 * right / n if n else float("nan")


def parse_task(task: str) -> tuple[str, str, str]:
    """afrimmlu_direct_kin -> (AfriMMLU, kin, direct); afrimmlu_rag_kin -> (AfriMMLU, kin, rag)."""
    bench = "AfriMGSM" if "mgsm" in task else "AfriMMLU" if "mmlu" in task else task
    lang = "eng" if task.endswith("_eng") or "_eng_" in task else "kin" if task.endswith("_kin") or "_kin_" in task else "?"
    kind = "rag" if "_rag" in task else "direct"
    return bench, lang, kind


def collect() -> list[dict]:
    latest: dict[tuple, tuple[str, Path, int]] = {}
    for p in RAW.rglob("samples_*.jsonl*"):
        rel = p.relative_to(RAW).parts
        if len(rel) < 5 or "smoke" in rel:
            continue
        m = FNAME.search(p.name)
        if not m:
            continue
        model, fmt, setting = rel[-4], rel[-3], "/".join(rel[:-4])
        setting = re.sub(r"/afrimgsm$", "", setting)  # rag/<run>/afrimgsm/...: the benchmark comes from the task name
        key = (setting, model, fmt, m["task"], int(m["k"]))
        prev = latest.get(key)
        cnt = (prev[2] + 1) if prev else 1
        if prev is None or m["ts"] > prev[0]:
            latest[key] = (m["ts"], p, cnt)
        else:
            latest[key] = (prev[0], prev[1], cnt)
    rows = []
    for (setting, model, fmt, task, k), (ts, p, cnt) in sorted(latest.items()):
        n, acc = score_file(p)
        bench, lang, kind = parse_task(task)
        rows.append(dict(setting=setting, model=model, format=fmt.replace("_eng", ""), lang=lang, bench=bench,
                         kind=kind, task=task, prompt=k, n=n, acc=round(acc, 2), n_logs=cnt,
                         file=str(p.relative_to(ROOT))))
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    g = defaultdict(list)
    for r in rows:
        g[(r["setting"], r["model"], r["format"], r["lang"], r["bench"], r["kind"])].append(r)
    out = []
    for (setting, model, fmt, lang, bench, kind), rs in sorted(g.items()):
        accs = [r["acc"] for r in sorted(rs, key=lambda r: r["prompt"])]
        out.append(dict(setting=setting, model=model, format=fmt, lang=lang, bench=bench, kind=kind,
                        prompts=len(accs), n=rs[0]["n"], best=round(max(accs), 1), mean=round(st.mean(accs), 1),
                        sd=round(st.stdev(accs), 1) if len(accs) > 1 else 0.0,
                        per_prompt=" ".join(f"{a:.1f}" for a in accs)))
    return out


def pick_baseline(summ: list[dict]) -> dict:
    """One no-retrieval result per (model, format, lang, bench): 'baseline' if present, else a baseline rerun."""
    chosen = {}
    for s in summ:
        if s["kind"] != "direct" or s["prompts"] < 5:
            continue
        if not (s["setting"] == "baseline" or s["setting"].startswith("baseline/rerun") or s["setting"].startswith("rerun")):
            continue
        key = (s["model"], s["format"], s["lang"], s["bench"])
        rank = 0 if s["setting"] == "baseline" else 1
        if key not in chosen or rank < chosen[key][0]:
            chosen[key] = (rank, s)
    return {k: v[1] for k, v in chosen.items()}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}  ({len(rows)} rows)")


def text_color(rgba) -> str:
    r, g, b = rgba[:3]
    return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.5 else "#182131"


def heatmap(ax, M, rows, cols, cmap, norm, fmt, notes=None, texts=None):
    """Colour by M; cell text = fmt(value) (+ note on a second line), or texts[i][j] when given."""
    import numpy as np
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = M[i][j]
            if v != v:  # NaN: no run
                ax.text(j, i, "–", ha="center", va="center", fontsize=8, color="#9aa3ad")
                continue
            label = texts[i][j] if texts else fmt(v) + (f"\n{notes[i][j]}" if notes and notes[i][j] else "")
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=7.5, color=text_color(cmap(norm(v))))
    ax.set_xticks(range(len(cols)), cols, fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stat", choices=["mean", "best"], default="mean")
    ap.add_argument("--appendix", action="store_true",
                    help="retrieval view with every setting (k=3, no math, tags) -> *_retrieval_all.*; "
                         "default: plain k=1 runs only")
    ap.add_argument("--pick-by", choices=["mean", "best"], default="mean",
                    help="for the best-format table: choose nochat vs chat by the mean or by the best prompt")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm

    rows = collect()
    if not rows:
        raise SystemExit(f"no sample logs under {RAW}")
    summ = summarize(rows)
    write_csv(OUT / "all_results_long.csv", rows)
    write_csv(OUT / "all_results_summary.csv", summ)
    models = [m for m in MODEL_NAMES if any(s["model"] == m for s in summ)]

    # ---------- 1. Baselines: models x (bench, lang, format) ----------
    base = pick_baseline(summ)
    cols = [(b, l, f) for b in ("AfriMMLU", "AfriMGSM") for l in ("kin", "eng") for f in ("nochat", "chat")]
    cols = [c for c in cols if any((m, c[2], c[1], c[0]) in base for m in models)]
    M = [[base[(m, f, l, b)][a.stat] if (m, f, l, b) in base else float("nan") for (b, l, f) in cols] for m in models]
    notes = [[(f"±{base[(m, f, l, b)]['sd']:.1f}" if a.stat == "mean" else f"({base[(m, f, l, b)]['mean']:.1f})")
              if (m, f, l, b) in base else "" for (b, l, f) in cols] for m in models]
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.0 + 0.82 * len(cols), 0.6 + 0.52 * len(models)))
    heatmap(ax, M, [MODEL_NAMES[m] for m in models], [f"{b}\n{l} · {f}" for (b, l, f) in cols],
            plt.get_cmap("Blues"), Normalize(0, 100), lambda v: f"{v:.1f}", notes)
    ax.set_title(f"No retrieval: accuracy (%), {a.stat} of 5 prompts" + (" ± SD" if a.stat == "mean" else " (mean)"),
                 fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "heatmap_baselines.pdf")
    fig.savefig(FIG / "heatmap_baselines.png", dpi=200)
    print(f"wrote results/figures/heatmap_baselines.pdf")

    # ---------- 2. Retrieval (kin): (model, format) x (benchmark, setting); colour = change vs no retrieval ----------
    rag = [s for s in summ if s["kind"] == "rag" and s["lang"] == "kin" and s["prompts"] == 5
           and s["setting"].startswith("rag/") and "rerun" not in s["setting"]]
    order = [("bm25", 0), ("kinyacolbert-wkin", 2), ("kinyacolbert", 1)]
    rcols = []  # (benchmark, setting); setting "none" = no retrieval
    for bench in ("AfriMMLU", "AfriMGSM"):
        st_b = sorted({s["setting"][4:] for s in rag if s["bench"] == bench})
        if not a.appendix:
            st_b = [x for x in st_b if re.fullmatch(r".+-k1", x)]  # main text: plain k=1 runs only
        st_b.sort(key=lambda x: (next((v for k_, v in order if x.startswith(k_)), 9), x))
        if st_b:
            rcols += [(bench, "none")] + [(bench, x) for x in st_b]
    settings = [c for c in rcols if c[1] != "none"]
    suffix = "_all" if a.appendix else ""
    rrows = [(m, f) for m in models for f in ("nochat", "chat")
             if any(s["model"] == m and s["format"] == f for s in rag)]
    idx = {(s["model"], s["format"], s["bench"], s["setting"][4:]): s for s in rag}
    D, N, labels = [], [], []
    for (m, f) in rrows:
        row_d, row_n = [], []
        for (bench, st_) in rcols:
            b = base.get((m, f, "kin", bench))
            s = b if st_ == "none" else idx.get((m, f, bench, st_))
            if s is None:
                row_d.append(float("nan")); row_n.append("")
                continue
            v = s[a.stat]
            row_d.append(0.0 if st_ == "none" else (v - b[a.stat] if b else float("nan")))
            row_n.append(f"{v:.1f}")
        D.append(row_d); N.append(row_n); labels.append(f"{MODEL_NAMES[m]} · {f}")
    if settings:
        import numpy as np
        lim = max(3.0, float(np.nanmax(np.abs(np.array(D, dtype=float)))))
        fig, ax = plt.subplots(figsize=(2.2 + 1.15 * len(rcols), 1.0 + 0.42 * len(rrows)))
        # cell text = accuracy and change; colour = change vs no retrieval (blue up, red down, white ~0)
        T = [[(n if rcols[j][1] == "none" else f"{n}\n({d:+.1f})") if n else ""
              for j, (n, d) in enumerate(zip(nr, dr))] for nr, dr in zip(N, D)]
        colnames = [f"{bench}\n" + ("no retrieval" if x == "none" else
                                     pretty(x).replace(" (", "\n(").replace(" k=", "\nk=").replace(", ", "\n"))
                    for (bench, x) in rcols]
        heatmap(ax, D, labels, colnames, plt.get_cmap("RdBu"), TwoSlopeNorm(0, -lim, lim), lambda v: "", texts=T)
        for j in range(1, len(rcols)):  # separate the benchmarks
            if rcols[j][0] != rcols[j - 1][0]:
                ax.axvline(j - 0.5, color="#182131", linewidth=1.2)
        ax.set_title(f"Kinyarwanda with retrieval: accuracy (%), {a.stat} of 5 prompts\n"
                     f"(change vs no retrieval in brackets; colour: blue = higher, red = lower)", fontsize=9, loc="left")
        fig.tight_layout()
        fig.savefig(FIG / f"heatmap_retrieval{suffix}.pdf")
        fig.savefig(FIG / f"heatmap_retrieval{suffix}.png", dpi=200)
        print(f"wrote results/figures/heatmap_retrieval{suffix}.pdf  (columns: "
              f"{', '.join(b + ' ' + x for b, x in rcols)})")

    # ---------- 3. LaTeX tables (best / mean) ----------
    TAB.mkdir(parents=True, exist_ok=True)
    def bm(s):
        return f"{s['best']:.1f} / {s['mean']:.1f}" if s else "--"
    head = " & ".join(["Model"] + [f"{b} {l} {f}" for (b, l, f) in cols])
    lines = ["\\begin{table*}[t]", "\\centering\\small", "\\begin{adjustbox}{max width=\\textwidth}",
             f"\\begin{{tabular}}{{l{'c' * len(cols)}}}", "\\toprule", head + " \\\\", "\\midrule"]
    for m in models:
        lines.append(" & ".join([MODEL_NAMES[m]] + [bm(base.get((m, f, l, b))) for (b, l, f) in cols]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
              "\\caption{Accuracy (\\%) without retrieval, best / mean over five prompts. nochat: raw IrokoBench prompt; "
              "chat: the model's chat template.}", "\\label{tab:all-baselines}", "\\end{table*}"]
    (TAB / "all_baselines.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if settings:
        groups = [(bench, sum(1 for c in rcols if c[0] == bench)) for bench in dict.fromkeys(c[0] for c in rcols)]
        lines = ["\\begin{table*}[t]", "\\centering\\small", "\\begin{adjustbox}{max width=\\textwidth}",
                 f"\\begin{{tabular}}{{l{'c' * len(rcols)}}}", "\\toprule",
                 " & ".join([""] + [f"\\multicolumn{{{n}}}{{c}}{{{bench}}}" for bench, n in groups]) + " \\\\",
                 " & ".join(["Model, format"] + ["none" if x == "none" else pretty(x) for _, x in rcols]) + " \\\\",
                 "\\midrule"]
        for (m, f), lab in zip(rrows, labels):
            cells = [bm(base.get((m, f, "kin", bench)) if x == "none" else idx.get((m, f, bench, x)))
                     for bench, x in rcols]
            lines.append(" & ".join([lab.replace(" ·", ",")] + cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
                  "\\caption{Kinyarwanda with retrieved passages, best / mean over five prompts (\\%).}",
                  f"\\label{{tab:all-retrieval{suffix}}}", "\\end{table*}"]
        (TAB / f"all_retrieval{suffix}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/tables/all_baselines.tex" + (f", all_retrieval{suffix}.tex" if settings else ""))

    # ---------- 4. Each model in its better format (nochat or chat), per benchmark and language ----------
    bcols = [(b, l) for b in ("AfriMMLU", "AfriMGSM") for l in ("kin", "eng")]
    best_rows, BM, BN = [], [], []
    for m in models:
        rowv, rown = [], []
        for (b, l) in bcols:
            cands = [base[(m, f, l, b)] for f in ("nochat", "chat") if (m, f, l, b) in base]
            if not cands:
                rowv.append(float("nan")); rown.append(""); continue
            w = max(cands, key=lambda s_: (s_[a.pick_by], s_["mean"]))
            other = [c for c in cands if c is not w]
            best_rows.append(dict(model=m, bench=b, lang=l, chosen_format=w["format"], best=w["best"], mean=w["mean"],
                                  sd=w["sd"], other_format=other[0]["format"] if other else "",
                                  other_best=other[0]["best"] if other else "", other_mean=other[0]["mean"] if other else "",
                                  setting=w["setting"]))
            rowv.append(w[a.stat]); rown.append(w["format"])
        BM.append(rowv); BN.append(rown)
    if best_rows:
        write_csv(OUT / "best_format_summary.csv", best_rows)
        fig, ax = plt.subplots(figsize=(1.6 + 1.0 * len(bcols), 0.6 + 0.52 * len(models)))
        heatmap(ax, BM, [MODEL_NAMES[m] for m in models], [f"{b}\n{l}" for (b, l) in bcols],
                plt.get_cmap("Blues"), Normalize(0, 100), lambda v: f"{v:.1f}", BN)
        ax.set_title(f"Each model in its better format: accuracy (%), {a.stat} of 5 prompts", fontsize=9, loc="left")
        fig.tight_layout()
        fig.savefig(FIG / "heatmap_best_format.pdf")
        fig.savefig(FIG / "heatmap_best_format.png", dpi=200)
        bi = {(r["model"], r["bench"], r["lang"]): r for r in best_rows}
        lines = ["\\begin{table}[t]", "\\centering\\small", "\\begin{adjustbox}{max width=\\columnwidth}",
                 f"\\begin{{tabular}}{{l{'c' * len(bcols)}}}", "\\toprule",
                 " & ".join(["Model"] + [f"{b} {l}" for (b, l) in bcols]) + " \\\\", "\\midrule"]
        for m in models:
            cells = []
            for (b, l) in bcols:
                r = bi.get((m, b, l))
                cells.append(f"{r['best']:.1f} / {r['mean']:.1f}$^{{\\mathrm{{{'c' if r['chosen_format'] == 'chat' else 'n'}}}}}$"
                             if r else "--")
            lines.append(" & ".join([MODEL_NAMES[m]] + cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
                  f"\\caption{{Accuracy (\\%) of each model in its better prompt format, best / mean over five prompts. "
                  f"Format chosen by the {'mean' if a.pick_by == 'mean' else 'best prompt'}: $^\\mathrm{{n}}$ nochat "
                  f"(raw IrokoBench prompt), $^\\mathrm{{c}}$ chat template.}}", "\\label{tab:best-format}", "\\end{table}"]
        (TAB / "best_format.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("wrote results/figures/heatmap_best_format.pdf, results/tables/best_format.tex")

    missing = [(m, b, l, f) for m in models for (b, l, f) in cols if (m, f, l, b) not in base]
    if missing:
        print("no complete 5-prompt no-retrieval run for:", "; ".join(" ".join(x) for x in missing))


if __name__ == "__main__":
    main()
