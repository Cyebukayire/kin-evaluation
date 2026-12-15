#!/usr/bin/env python3
"""Turn KinyaColBERT rankings into (query, positive, negative) triples for DeepKIN's trainer.

For every (title, positive passage) pair we write two triples:
  hard   : a passage from another article ranked 2-10 by the original (agriculture) KinyaColBERT.
           The top-ranked one is skipped because it is the most likely to actually answer the title.
  random : a random passage from another article.
Training triples never use passages from dev articles; dev triples (for validation loss) may use any
passage from another article.

Also writes query/passage files without empty parses (DeepKIN's dataset would fail on them).

Outputs (in --out): train_triples.tsv, dev_triples.tsv, queries.id, parsed_queries.txt,
                    passages.id, parsed_passages.txt, triples_stats.txt
"""
import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", required=True, help="ranks.tsv from colbert_rank.py (original model, all queries)")
    ap.add_argument("--positives", required=True)
    ap.add_argument("--passage-article", required=True)
    ap.add_argument("--query-ids", required=True)
    ap.add_argument("--query-text", required=True, help="parsed")
    ap.add_argument("--passage-ids", required=True)
    ap.add_argument("--passage-text", required=True, help="parsed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hard-from", type=int, default=2, help="first rank (1-based) eligible as hard negative")
    ap.add_argument("--hard-to", type=int, default=10)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    qids, qtxt = read_lines(a.query_ids), read_lines(a.query_text)
    pids, ptxt = read_lines(a.passage_ids), read_lines(a.passage_text)
    if len(qids) != len(qtxt) or len(pids) != len(ptxt):
        sys.exit("query or passage id/text line counts differ")
    good_q = {q for q, t in zip(qids, qtxt) if t.strip()}
    good_p = {p for p, t in zip(pids, ptxt) if t.strip()}

    art, split_of_p = {}, {}
    for l in read_lines(a.passage_article):
        p, k, s = l.split("\t")
        art[p], split_of_p[p] = k, s
    train_pool = [p for p in pids if p in good_p and split_of_p.get(p) == "train"]
    all_pool = [p for p in pids if p in good_p and p in art]

    positives = defaultdict(list)
    qsplit = {}
    for l in read_lines(a.positives):
        q, p, s = l.split("\t")
        if q in good_q and p in good_p:
            positives[q].append(p)
            qsplit[q] = s
    ranks = {}
    for l in read_lines(a.ranks):
        q, lst = l.split("\t")
        ranks[q] = lst.split(",") if lst else []

    stats = defaultdict(int)
    files = {s: open(out / f"{s}_triples.tsv", "w", encoding="utf-8") for s in ("train", "dev")}
    for q, plist in positives.items():
        s = qsplit[q]
        qart = art[plist[0]]
        ok = (lambda p: p in good_p and art.get(p) != qart and (s == "dev" or split_of_p.get(p) == "train"))
        cands = [p for p in ranks.get(q, []) if ok(p)][a.hard_from - 1 : a.hard_to]
        pool = train_pool if s == "train" else all_pool
        for p in plist:
            if cands:
                files[s].write(f"{q}\t{p}\t{rng.choice(cands)}\n")
                stats[f"{s}_hard"] += 1
            else:
                stats[f"{s}_no_hard_candidate"] += 1
            for _ in range(20):
                n = rng.choice(pool)
                if art.get(n) != qart:
                    files[s].write(f"{q}\t{p}\t{n}\n")
                    stats[f"{s}_random"] += 1
                    break
    for f in files.values():
        f.close()

    # Clean id/text files (no empty parses), line-aligned.
    with open(out / "queries.id", "w", encoding="utf-8") as fi, open(out / "parsed_queries.txt", "w", encoding="utf-8") as ft:
        for q, t in zip(qids, qtxt):
            if q in good_q:
                fi.write(q + "\n"); ft.write(t + "\n")
    with open(out / "passages.id", "w", encoding="utf-8") as fi, open(out / "parsed_passages.txt", "w", encoding="utf-8") as ft:
        for p, t in zip(pids, ptxt):
            if p in good_p:
                fi.write(p + "\n"); ft.write(t + "\n")
    stats["empty_query_parses"] = len(qids) - len(good_q)
    stats["empty_passage_parses"] = len(pids) - len(good_p)
    with open(out / "triples_stats.txt", "w") as f:
        for k in sorted(stats):
            print(f"{k}: {stats[k]}")
            f.write(f"{k}: {stats[k]}\n")


if __name__ == "__main__":
    main()