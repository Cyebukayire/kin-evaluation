"""Which questions does a retrieval run get right that the baseline gets wrong (and the reverse)?

    python analysis/compare_runs.py \
        --base results/raw/baseline/gemma2-27b/nochat --base-task afrimmlu_direct_kin \
        --rag  results/raw/rag/kinyacolbert-k1/gemma2-27b/nochat --rag-task afrimmlu_rag_kin

Matches questions by doc_id, prompt by prompt (prompt k of the retrieval run vs prompt k of the baseline).
Prints for each prompt: accuracy of both runs, questions gained (rag right, base wrong) and lost (base right,
rag wrong), and an exact McNemar p-value. Then, across all five prompts: questions the retrieval run gets
right on >= 4 prompts while the baseline gets right on <= 1 ("reliable gains"), and the reverse ("reliable
losses"), with counts by subject.

Writes results/analysis/compare_<rag name>_vs_base.csv (one row per question: k of 5 for each run, subject)
and results/analysis/compare_<rag name>_vs_base_examples.txt (each reliable gain/loss: question, retrieved
passage, options, gold, both runs' picks). The examples file contains retrieved passages: keep it out of git.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"


def args_list(s: dict) -> list[list]:
    a = s.get("arguments", [])
    if isinstance(a, dict):
        return [[v.get("arg_0"), v.get("arg_1")] for _, v in sorted(a.items(), key=lambda kv: int(kv[0].rsplit("_", 1)[-1]))]
    return [list(x) if isinstance(x, (list, tuple)) else [x, None] for x in a]


def first_ll(r) -> float:
    while isinstance(r, (list, tuple)):
        r = r[0]
    return float(r)


def load(folder: str, task: str) -> dict[str, dict[int, dict]]:
    """prompt -> doc_id -> {right, pick, gold, input, options, subject}; newest file per prompt."""
    files = defaultdict(list)
    for f in Path(folder).rglob(f"samples_{task}_prompt_*.jsonl.gz"):
        files[re.search(r"prompt_(\d+)", f.name).group(1)].append(f)
    runs = {}
    for p, fs in sorted(files.items()):
        f = max(fs, key=lambda x: x.stat().st_mtime)
        runs[p] = {}
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                s = json.loads(line)
                if "exact_match" in s and s.get("filter") not in (None, "flexible-extract"):
                    continue  # AfriMGSM logs one line per filter: keep IrokoBench's flexible-extract score
                pairs = args_list(s)
                if "acc" in s:  # multiple choice: the pick is the option with the highest log-likelihood
                    lls = [first_ll(r) for r in s.get("resps", [])]
                    pick = max(range(len(lls)), key=lls.__getitem__) if lls else None
                else:           # generation (AfriMGSM): no options; keep the extracted answer instead
                    fr = s.get("filtered_resps") or [""]
                    pick = str(fr[0] if not isinstance(fr[0], list) else fr[0][0])
                doc = s.get("doc", {})
                runs[p][s["doc_id"]] = {"right": bool(s.get("acc", s.get("exact_match", 0))), "pick": pick,
                                        "gold": s.get("target"), "input": pairs[0][0] if pairs else "",
                                        "options": [str(x[1]).strip() for x in pairs],
                                        "subject": doc.get("subject", "")}
        print(f"  loaded {f.relative_to(ROOT) if f.is_relative_to(ROOT) else f}  ({len(runs[p])} questions)")
    return runs


def mcnemar(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)


def passage(text: str) -> str:
    m = re.search(r"Context:\s*(.*?)\n\s*Question:", text or "", re.S)
    return m.group(1).strip() if m else "(no passage found)"


def question(text: str) -> str:
    m = re.search(r"Question:\s*(.*?)\n", text or "")
    return m.group(1).strip() if m else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-task", required=True)
    ap.add_argument("--rag", required=True)
    ap.add_argument("--rag-task", required=True)
    a = ap.parse_args()

    print("baseline:")
    base = load(a.base, a.base_task)
    print("retrieval:")
    rag = load(a.rag, a.rag_task)
    prompts = sorted(set(base) & set(rag))
    if not prompts:
        raise SystemExit("no prompt numbers in common; check --base-task / --rag-task")

    print(f"\n{'prompt':>6} {'base':>6} {'rag':>6} {'gained':>7} {'lost':>5} {'McNemar p':>10}")
    for p in prompts:
        ids = sorted(set(base[p]) & set(rag[p]))
        g = sum(rag[p][i]["right"] and not base[p][i]["right"] for i in ids)
        l = sum(base[p][i]["right"] and not rag[p][i]["right"] for i in ids)
        acc = lambda r: 100 * sum(r[i]["right"] for i in ids) / len(ids)
        print(f"{p:>6} {acc(base[p]):6.1f} {acc(rag[p]):6.1f} {g:7d} {l:5d} {mcnemar(g, l):10.4f}")

    ids = sorted(set.intersection(*[set(base[p]) & set(rag[p]) for p in prompts]))
    kb = {i: sum(base[p][i]["right"] for p in prompts) for i in ids}
    kr = {i: sum(rag[p][i]["right"] for p in prompts) for i in ids}
    subj = {i: rag[prompts[0]][i]["subject"] or base[prompts[0]][i]["subject"] for i in ids}
    n = len(prompts)
    hi, lo = n - 1, 1  # >= 4 of 5 vs <= 1 of 5
    gains = [i for i in ids if kr[i] >= hi and kb[i] <= lo]
    losses = [i for i in ids if kb[i] >= hi and kr[i] <= lo]
    print(f"\nacross {n} prompts: reliable gains (rag >= {hi}/{n}, base <= {lo}/{n}): {len(gains)}; "
          f"reliable losses: {len(losses)}; McNemar p {mcnemar(len(gains), len(losses)):.4f}")
    print("gains by subject: ", dict(Counter(subj[i] for i in gains)))
    print("losses by subject:", dict(Counter(subj[i] for i in losses)))

    OUT.mkdir(parents=True, exist_ok=True)
    rag_dir = Path(a.rag).resolve()
    raw = (ROOT / "results" / "raw").resolve()
    name = rag_dir.relative_to(raw).as_posix().replace("/", "_") if rag_dir.is_relative_to(raw) else rag_dir.name
    csv = OUT / f"compare_{name}_vs_base.csv"
    with open(csv, "w", encoding="utf-8") as fh:
        fh.write("doc_id,subject,k_base,k_rag\n")
        for i in ids:
            fh.write(f"{i},{subj[i]},{kb[i]},{kr[i]}\n")
    p0 = prompts[0]
    L = "ABCDEFGH"
    lines = []
    for label, group in [("RELIABLE GAINS (retrieval right, baseline wrong)", gains),
                         ("RELIABLE LOSSES (baseline right, retrieval wrong)", losses)]:
        lines += ["#" * 100, f"{label}: {len(group)}", "#" * 100, ""]
        for i in group:
            r, b = rag[p0][i], base[p0][i]
            gold = int(r["gold"]) if str(r["gold"]).isdigit() else r["gold"]
            lines += ["=" * 100, f"doc_id {i} | {subj[i]} | right on k of {n} prompts: base {kb[i]}, rag {kr[i]}",
                      f"QUESTION: {question(r['input'])}", f"PASSAGE: {passage(r['input'])}"]
            if isinstance(r["pick"], str):  # AfriMGSM: generated answers, no options
                lines.append(f"GOLD: {r['gold']} | rag answer: {r['pick']} | base answer: {b['pick']}")
                lines.append(f"(answers shown for prompt {p0})")
                lines.append("")
                continue
            lines.append("OPTIONS:")
            for j, o in enumerate(r["options"]):
                tags = (" <- gold" if j == gold else "") + (" <- rag pick" if j == r["pick"] else "") + \
                       (" <- base pick" if j == b["pick"] else "")
                lines.append(f"  {L[j]}. {o}{tags}")
            lines.append(f"(picks shown for prompt {p0})")
            lines.append("")
    ex = OUT / f"compare_{name}_vs_base_examples.txt"
    ex.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {csv.relative_to(ROOT)}\nwrote {ex.relative_to(ROOT)}  (contains passages: keep out of git)")


if __name__ == "__main__":
    main()
