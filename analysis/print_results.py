"""Print every result as one table (best prompt and mean over 5 prompts, one row each), for the paper tables.

Reads results/analysis/all_results_summary.csv, which analysis/all_results.py writes from the sample logs.
Rows: each model without retrieval, then "<retriever> + <model>" for every k=1 retrieval run;
every entry has a "best" row (best prompt) and a "mean" row (mean over 5 prompts).
Columns: AfriMMLU and AfriMGSM x nochat and chat (Kinyarwanda); --eng adds the English columns (no retrieval).
"-" means no complete 5-prompt run.

    srun --partition=h100hour --time=00:15:00 --cpus-per-task=2 --mem=8G \
        bash -c "python analysis/all_results.py > /dev/null && python analysis/print_results.py"
    python analysis/print_results.py --eng --all      # + English columns, + k=3 / no-math / tagged runs
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "analysis" / "all_results_summary.csv"
MODELS = {"gemma2-27b": "Gemma 2 27B", "gemma4-31b": "Gemma 4 31B", "qwen38-27b": "Qwen 3.8 27B",
          "gptoss-20b": "gpt-oss-20b", "gptoss-120b": "gpt-oss-120b"}


def retriever_name(run: str) -> str:
    """kinyacolbert-k1 -> KinyaColBERT (released, agricultural); kinyacolbert-wkin-k1 -> Fine-tuned KinyaColBERT (W-Kin)."""
    name = ("Fine-tuned KinyaColBERT" if run.startswith("kinyacolbert-wkin") else
            "KinyaColBERT (agri.)" if run.startswith("kinyacolbert") else "BM25" if run.startswith("bm25") else run)
    k = re.search(r"-k(\d+)", run)
    extra = re.sub(r"^.*?-k\d+-?", "", run)
    return name + ("" if (k and k.group(1) == "1" and not extra) else f" [k={k.group(1) if k else '?'}{', ' + extra if extra else ''}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eng", action="store_true", help="add English columns (no-retrieval rows only)")
    ap.add_argument("--all", action="store_true", help="include k=3, no-math and tagged retrieval runs")
    a = ap.parse_args()
    if not SUMMARY.exists():
        raise SystemExit(f"missing {SUMMARY}: run analysis/all_results.py first")
    rows = list(csv.DictReader(open(SUMMARY, encoding="utf-8")))

    cols = [(b, "kin", f) for b in ("AfriMMLU", "AfriMGSM") for f in ("nochat", "chat")]
    if a.eng:
        cols += [(b, "eng", f) for b in ("AfriMMLU", "AfriMGSM") for f in ("nochat", "chat")]

    # no-retrieval: 'baseline' folder first, else a baseline rerun (same rule as all_results.py)
    base = {}
    for r in rows:
        if r["kind"] != "direct" or int(r["prompts"]) < 5:
            continue
        if not (r["setting"] == "baseline" or r["setting"].startswith(("baseline/rerun", "rerun"))):
            continue
        key = (r["model"], r["bench"], r["lang"], r["format"])
        rank = 0 if r["setting"] == "baseline" else 1
        if key not in base or rank < base[key][0]:
            base[key] = (rank, r)
    base = {k: v[1] for k, v in base.items()}

    rag = {}
    for r in rows:
        if r["kind"] != "rag" or int(r["prompts"]) < 5 or not r["setting"].startswith("rag/") or "rerun" in r["setting"]:
            continue
        run = r["setting"][4:]
        if not a.all and not re.fullmatch(r".+-k1", run):
            continue
        rag[(run, r["model"], r["bench"], r["lang"], r["format"])] = r

    def cells(rs):  # one row per statistic, so every cell holds one number (heatmap-friendly)
        return {st: [f"{float(r[st]):.1f}" if r else "-" for r in rs] for st in ("best", "mean")}

    table = []
    for m in MODELS:
        if any(k[0] == m for k in base):
            c = cells([base.get((m, b, l, f)) for (b, l, f) in cols])
            table += [(MODELS[m], "best", c["best"]), ("", "mean", c["mean"])]
    order = {"BM25": 0, "KinyaColBERT (agri.)": 1, "Fine-tuned KinyaColBERT": 2}
    runs = sorted({k[0] for k in rag}, key=lambda x: (order.get(retriever_name(x).split(" [")[0], 9), x))
    for run in runs:
        for m in MODELS:
            if any(k[0] == run and k[1] == m for k in rag):
                c = cells([rag.get((run, m, b, l, f)) for (b, l, f) in cols])
                table += [(f"{retriever_name(run)} + {MODELS[m]}", "best", c["best"]), ("", "mean", c["mean"])]

    head = ["Model", "stat"] + [f"{b} {l} {f}" for (b, l, f) in cols]
    w0 = max(len(head[0]), *(len(r[0]) for r in table))
    w = [max(len(h), 6) for h in head[2:]]
    print("accuracy (%): best prompt and mean over 5 prompts; retrieval rows: k=1 unless marked")
    print(head[0].ljust(w0) + " | stat | " + " | ".join(h.rjust(x) for h, x in zip(head[2:], w)))
    print("-" * (w0 + 7 + sum(x + 3 for x in w)))
    for name, stat, vals in table:
        print(name.ljust(w0) + f" | {stat:<4} | " + " | ".join(v.rjust(x) for v, x in zip(vals, w)))


if __name__ == "__main__":
    main()