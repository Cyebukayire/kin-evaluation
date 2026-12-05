"""Find AfriMMLU questions that illustrate the length bias (Kinyarwanda, nochat), for one worked example.

A good example: the correct option is the longest, Gemma 2 is right under >= 4 of 5 prompts, gpt-oss-120b is
wrong under all 5 and picked the shortest option under all 5. Candidates are ranked by how much longer the
correct option is than the shortest one.

For each candidate it prints the question, every option with its word count, the correct option, and which
option Gemma 2 and gpt-oss-120b chose under each prompt (highest log-likelihood), plus the English version of
the question when English sample files exist. Writes results/analysis/a1_examples_kin.txt (also printed).

    python analysis/a1_find_examples.py            # top 8
    python analysis/a1_find_examples.py --n 15
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "results" / "analysis" / "question_features_kin.csv"
OUT = ROOT / "results" / "analysis" / "a1_examples_kin.txt"
RAW = ROOT / "results" / "raw"
LETTERS = "ABCD"


def model_dir(model: str) -> Path | None:
    base = RAW / "baseline" / model / "nochat"
    if base.exists():
        return base
    reruns = sorted(RAW.glob(f"rerun-*/{model}/nochat"))
    return reruns[-1] if reruns else None


def sample_files(model: str, lang: str) -> list[Path]:
    d = model_dir(model)
    if d is None:
        return []
    files = [f for f in d.rglob("samples_*.jsonl.gz") if "afrimmlu" in f.name.lower()]
    return sorted(f for f in files if re.search(rf"[_-]{lang}([_-]|\.|$)", f.name))


def prompt_id(path: Path) -> str:
    m = re.search(r"prompt[_-]?(\d)", path.name)
    return f"p{m.group(1)}" if m else path.stem


def choices_of(doc: dict) -> list[str]:
    c = doc.get("choices") or doc.get("options")
    if isinstance(c, str):
        try:
            c = ast.literal_eval(c)
        except (ValueError, SyntaxError):
            c = [c]
    return [str(x) for x in c]


def load(model: str, lang: str) -> tuple[dict, dict]:
    """doc_id -> doc (from the first prompt file), and doc_id -> {prompt: chosen index}."""
    docs, chosen = {}, {}
    for f in sample_files(model, lang):
        p = prompt_id(f)
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                s = json.loads(line)
                i = s["doc_id"]
                docs.setdefault(i, s["doc"])
                lls = [r[0] if isinstance(r, (list, tuple)) else r for r in s.get("filtered_resps", [])]
                lls = [float(x[0]) if isinstance(x, (list, tuple)) else float(x) for x in lls]
                if lls:
                    chosen.setdefault(i, {})[p] = max(range(len(lls)), key=lls.__getitem__)
    return docs, chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    f = pd.read_csv(FEATURES)
    f = f[f.task == "afrimmlu"]
    k = f.pivot(index="doc_id", columns="model", values="k_of_5")
    short = f.pivot(index="doc_id", columns="model", values="chose_shortest_k_of_5")
    q = f.drop_duplicates("doc_id").set_index("doc_id")
    ok = ((q.gold_is_longest == 1) & (q.gold_is_shortest == 0) & (k["gemma2-27b"] >= 4)
          & (k["gptoss-120b"] == 0) & (short["gptoss-120b"] == 5))
    cand = q[ok].copy()
    cand["k_gemma2"], cand["k_qwen"] = k["gemma2-27b"], k.get("qwen38-27b")
    cand["k_oss20"], cand["k_oss120"] = k.get("gptoss-20b"), k["gptoss-120b"]

    docs, g_choice = load("gemma2-27b", "kin")
    _, o_choice = load("gptoss-120b", "kin")
    eng_docs, _ = load("gemma2-27b", "eng")

    rows = []
    for i, r in cand.iterrows():
        doc = docs.get(i)
        if doc is None:
            continue
        opts = choices_of(doc)
        lens = [len(o.split()) for o in opts]
        rows.append((max(lens) - min(lens), i, r, doc, opts, lens))
    rows.sort(key=lambda t: (-t[0], t[1]))

    out = [f"{len(rows)} candidate questions (correct option longest; Gemma 2 >=4/5; gpt-oss-120b 0/5, "
           f"picked shortest 5/5). Showing {min(args.n, len(rows))}.\n"]
    for gap, i, r, doc, opts, lens in rows[: args.n]:
        out.append("=" * 100)
        out.append(f"doc_id {i} | subject {r.get('subject', '')} | correct option is {gap} words longer than the shortest")
        out.append(f"k of 5 right: Gemma 2 {r.k_gemma2}, Qwen {r.k_qwen}, gpt-oss-20b {r.k_oss20}, gpt-oss-120b {r.k_oss120}")
        out.append(f"KIN question: {doc.get('question', r.get('question', ''))}")
        for j, (o, n) in enumerate(zip(opts, lens)):
            mark = "  <- correct" if str(doc.get("answer", "")).strip().upper()[:1] == LETTERS[j] or str(r.get("gold", "")).strip() == o.strip() else ""
            out.append(f"   {LETTERS[j]} ({n:2d} words) {o}{mark}")
        out.append("Gemma 2 chose:      " + ", ".join(f"{p}={LETTERS[c]}" for p, c in sorted(g_choice.get(i, {}).items())))
        out.append("gpt-oss-120b chose: " + ", ".join(f"{p}={LETTERS[c]}" for p, c in sorted(o_choice.get(i, {}).items())))
        e = eng_docs.get(i)
        if e is not None:
            out.append(f"ENG question: {e.get('question', '')}")
            for j, o in enumerate(choices_of(e)):
                out.append(f"   {LETTERS[j]} {o}")
    text = "\n".join(out)
    OUT.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()