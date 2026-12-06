"""Export every lm-eval sample file into a readable text file: exact input, output, extracted answer, gold, score.

    python analysis/export_readable.py                       # everything under results/raw (skips smoke tests)
    python analysis/export_readable.py --roots results/raw/baseline
    python analysis/export_readable.py --include-smoke

For each results/raw/<...>/samples_<task>_<lang>_prompt_<k>_<time>.jsonl.gz it writes
results/readable/<same folders>/<task>_<lang>_prompt_<k>.txt, one block per question, in doc_id order:

  AfriMGSM: the full input (chat template / appended passage included), raw output, what strict-match and
            flexible-extract extracted, gold, right/wrong.
  AfriMMLU: the full input, each option with its log-likelihood and word count, the model's pick, the gold,
            acc and acc_norm.

It also writes results/readable/index.csv: one row per file with model folder, format folder, task, language,
prompt, number of questions and accuracy, so you can find the file you want.

The readable files contain dataset text and, for retrieval runs, the retrieved passages (KINNEWS). Keep
results/readable/ out of git (the script adds it to .gitignore if it is missing).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "readable"
BAR = "=" * 100
NAME = re.compile(r"samples_(?P<task>.+?)_prompt_(?P<prompt>\d+)_\d{4}-\d{2}-\d{2}T")


def args_list(s: dict) -> list[list]:
    a = s.get("arguments", [])
    if isinstance(a, dict):
        return [[v.get("arg_0"), v.get("arg_1")] for _, v in sorted(a.items(), key=lambda kv: int(kv[0].rsplit("_", 1)[-1]))]
    return [list(x) if isinstance(x, (list, tuple)) else [x, None] for x in a]


def first_ll(r) -> float:
    while isinstance(r, (list, tuple)):
        r = r[0]
    return float(r)


def lang_of(task: str) -> str:
    m = re.search(r"_(kin|eng)(?:_|$)", task)
    return m.group(1) if m else ""


def export(path: Path) -> dict | None:
    m = NAME.search(path.name)
    if not m:
        return None
    task, prompt = m.group("task"), m.group("prompt")
    by_doc: dict[int, list] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            by_doc[s["doc_id"]].append(s)

    rel = path.parent.relative_to(RAW)
    dest = OUT / rel / f"{task}_prompt_{prompt}.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    n_right = 0
    lines = [f"source: {path.relative_to(ROOT)}", f"questions: {len(by_doc)}", ""]
    for doc_id in sorted(by_doc):
        rows = by_doc[doc_id]
        s = rows[0]
        pairs = args_list(s)
        lines += [BAR, f"doc_id {doc_id}   gold {s.get('target')!r}", BAR, "INPUT:", str(pairs[0][0]) if pairs else ""]
        if pairs and isinstance(pairs[0][1], dict):  # generative
            out = s["resps"][0][0] if s.get("resps") else ""
            lines += ["-" * 100, f"SETTINGS: {pairs[0][1]}", "-" * 100, f"OUTPUT ({len(out.split())} words):", out,
                      "-" * 100]
            flex = None
            for x in rows:
                lines.append(f"{x.get('filter', '?'):18s} extracted {x['filtered_resps'][0]!r}  exact_match {x.get('exact_match')}")
                if x.get("filter", "flexible-extract") == "flexible-extract":
                    flex = x.get("exact_match")
            ok = bool(flex)
        else:  # log-likelihood multiple choice
            lls = [first_ll(r) for r in s.get("resps", [])]
            pick = max(range(len(lls)), key=lls.__getitem__) if lls else None
            lines += ["-" * 100, "OPTIONS:"]
            for i, (pair, ll) in enumerate(zip(pairs, lls)):
                marks = (" <- pick" if i == pick else "") + (" <- gold" if s.get("target") in (i, str(i)) else "")
                lines.append(f"[{i}] logL {ll:9.3f}  {len(str(pair[1]).split()):2d} words  {str(pair[1]).strip()}{marks}")
            lines.append(f"acc {s.get('acc')}   acc_norm {s.get('acc_norm')}")
            ok = bool(s.get("acc"))
        lines.append("RIGHT" if ok else "WRONG")
        n_right += ok
        lines.append("")
    dest.write_text("\n".join(lines), encoding="utf-8")
    parts = rel.parts
    return {"file": str(dest.relative_to(ROOT)), "run": "/".join(parts[:-3]) or parts[0],
            "model": parts[-3] if len(parts) >= 3 else "", "format": parts[-2] if len(parts) >= 2 else "",
            "task": task, "lang": lang_of(task), "prompt": prompt, "questions": len(by_doc),
            "accuracy": round(100 * n_right / max(len(by_doc), 1), 1)}


def ensure_gitignored() -> None:
    gi = ROOT / ".gitignore"
    text = gi.read_text() if gi.exists() else ""
    if "results/readable" not in text:
        gi.write_text(text + ("" if text.endswith("\n") or not text else "\n") + "results/readable/\n")
        print("added results/readable/ to .gitignore")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="*", default=[str(RAW)])
    ap.add_argument("--include-smoke", action="store_true")
    a = ap.parse_args()
    ensure_gitignored()
    files = sorted({p for r in a.roots for p in Path(r).resolve().rglob("samples_*.jsonl.gz")})
    if not a.include_smoke:
        files = [p for p in files if "smoke" not in p.relative_to(RAW).parts]
    index = []
    for p in files:
        row = export(p)
        if row:
            index.append(row)
            print(f"{row['accuracy']:5.1f}  {row['file']}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(index[0]) if index else ["file"])
        w.writeheader()
        w.writerows(index)
    print(f"\n{len(index)} files exported to results/readable/  (list: results/readable/index.csv)")


if __name__ == "__main__":
    main()