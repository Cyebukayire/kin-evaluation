"""Print a model's wrong AfriMGSM answers so we can read them by hand.

    python analysis/peek_mgsm.py --model gemma4-31b --format chat --lang eng --prompt 1 --n 15
    python analysis/peek_mgsm.py --model gemma2-27b --format chat --lang eng --prompt 1 --n 15   # compare

For each wrong question (flexible-extract filter): the gold answer, the number that was extracted, whether the
gold number appears anywhere in the output, the output length in words, and the full raw output. A summary at
the top counts empty outputs, outputs where the gold number is present but not extracted, and output lengths.
Searches results/raw/**/<model>/<format>/ and uses the newest matching sample file.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def norm(x: str) -> str:
    return x.replace(",", "").rstrip(".").strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma4-31b")
    ap.add_argument("--format", default="chat")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--prompt", default="1")
    ap.add_argument("--n", type=int, default=15)
    a = ap.parse_args()

    files = [f for f in (ROOT / "results" / "raw").rglob(f"{a.model}/{a.format}/**/samples_*.jsonl.gz")
             if "afrimgsm" in f.name.lower() and re.search(rf"[_-]{a.lang}([_-]|\.)", f.name)
             and re.search(rf"prompt[_-]?{a.prompt}\b|prompt[_-]?{a.prompt}[_-]", f.name)]
    if not files:
        raise SystemExit(f"no AfriMGSM {a.lang} prompt {a.prompt} samples under results/raw/**/{a.model}/{a.format}/")
    f = max(files, key=lambda p: p.stat().st_mtime)
    print(f"file: {f.relative_to(ROOT)}\n")

    rows = []
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            if s.get("filter", "flexible-extract") != "flexible-extract":
                continue
            out = s["resps"][0][0] if s.get("resps") else ""
            gold = norm(str(s.get("target", "")))
            got = s["filtered_resps"][0] if s.get("filtered_resps") else ""
            nums = [norm(n) for n in NUM.findall(out)]
            rows.append({"id": s["doc_id"], "ok": bool(s.get("exact_match", 0)), "gold": gold, "got": got,
                         "out": out, "words": len(out.split()), "gold_in_out": gold in nums})

    wrong = [r for r in rows if not r["ok"]]
    words = sorted(r["words"] for r in rows)
    print(f"{len(rows)} questions, {len(rows) - len(wrong)} right ({100 * (len(rows) - len(wrong)) / len(rows):.1f}%)")
    print(f"output length in words: median {words[len(words) // 2]}, max {words[-1]}")
    print(f"empty outputs: {sum(r['words'] == 0 for r in rows)}")
    print(f"wrong but gold number appears in the output: {sum(r['gold_in_out'] for r in wrong)} of {len(wrong)}")
    print(f"wrong outputs at least as long as the longest 5%: "
          f"{sum(r['words'] >= words[int(0.95 * len(words))] for r in wrong)}  (possible cut-offs)\n")

    for r in wrong[: a.n]:
        print("=" * 90)
        print(f"doc {r['id']} | gold {r['gold']} | extracted {r['got']!r} | gold in output: {r['gold_in_out']} | {r['words']} words")
        print(r["out"] if r["out"].strip() else "<EMPTY OUTPUT>")


if __name__ == "__main__":
    main()