#!/usr/bin/env python3
"""Build title->passage queries from the W-Kin corpus for fine-tuning KinyaColBERT.

Each article's title becomes a query; its first few passages are the positives.
About 5% of articles (chosen by a hash of the article key, so the split is stable)
are held out as a dev set: they are used for validation loss and MRR@10 only, and
their passages are never used as training negatives.

Inputs
  --corpus       JSONL, one passage per line (needs a passage id and a title;
                 an article id is used if present, otherwise passages are grouped by title)
  --passage-ids  the passage id file that is line-aligned with the parsed passage text
                 used by KinyaColBERT (only these passages are kept)

Outputs (in --out)
  title_id.txt, title_text.txt   one query per line (plain text: parse title_text.txt with MorphoKIN)
  positives.tsv                  qid <TAB> pid <TAB> split(train|dev)
  passage_article.tsv            pid <TAB> article key <TAB> split
  build_stats.txt

Use --inspect first: it prints the field names and value types of the corpus
(no text), so you can set --id-field / --title-field / --article-field.
"""
import argparse
import hashlib
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

ID_CANDIDATES = ["id", "pid", "passage_id", "chunk_id", "_id"]
TITLE_CANDIDATES = ["title", "doc_title", "article_title", "heading"]
ARTICLE_CANDIDATES = ["doc_id", "article_id", "docid", "url", "source_id", "parent_id"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    sys.exit(f"{path}:{n}: bad JSON ({e})")


def pick(keys, wanted, candidates, what, required=True):
    if wanted:
        if wanted not in keys:
            sys.exit(f"--{what}-field '{wanted}' not in corpus keys: {sorted(keys)}")
        return wanted
    for c in candidates:
        if c in keys:
            return c
    if required:
        sys.exit(f"Could not find a {what} field among {sorted(keys)}; pass --{what}-field")
    return None


def clean(s):
    return " ".join(str(s).replace("\t", " ").split())


def in_dev(key, dev_pct):
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 10000
    return h < dev_pct * 100


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--passage-ids", help="line-aligned id file of the parsed passages")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--id-field")
    ap.add_argument("--title-field")
    ap.add_argument("--article-field")
    ap.add_argument("--max-pos", type=int, default=3, help="positives per article (first N passages)")
    ap.add_argument("--min-title-chars", type=int, default=3)
    ap.add_argument("--dev-pct", type=float, default=5.0)
    ap.add_argument("--inspect", action="store_true", help="print field names/types only and exit")
    a = ap.parse_args()

    if a.inspect:
        keys = defaultdict(set)
        n = 0
        for r in read_jsonl(a.corpus):
            n += 1
            for k, v in r.items():
                keys[k].add(type(v).__name__)
            if n >= 2000:
                break
        print(f"First {n} records. Fields (no values shown):")
        for k in sorted(keys):
            print(f"  {k}: {', '.join(sorted(keys[k]))}")
        return

    if not (a.passage_ids and a.out):
        sys.exit("--passage-ids and --out are required (or use --inspect)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    valid = set(l.rstrip("\n") for l in open(a.passage_ids, encoding="utf-8") if l.strip())

    first = next(read_jsonl(a.corpus))
    keys = set(first)
    idf = pick(keys, a.id_field, ID_CANDIDATES, "id")
    tf = pick(keys, a.title_field, TITLE_CANDIDATES, "title")
    af = pick(keys, a.article_field, ARTICLE_CANDIDATES, "article", required=False)
    print(f"Using id={idf} title={tf} article={af or '(grouped by title)'}")

    articles = OrderedDict()  # key -> {"title": str, "pids": [..]}
    n_rec = n_missing = 0
    for r in read_jsonl(a.corpus):
        n_rec += 1
        pid = str(r.get(idf, ""))
        if pid not in valid:
            n_missing += 1
            continue
        title = clean(r.get(tf, "") or "")
        key = str(r[af]) if af and r.get(af) not in (None, "") else "title::" + title
        art = articles.setdefault(key, {"title": title, "pids": []})
        art["pids"].append(pid)

    # A title shared by several articles is ambiguous as a query: drop those.
    title_count = defaultdict(int)
    for art in articles.values():
        title_count[art["title"].lower()] += 1

    stats = defaultdict(int)
    stats["corpus_records"] = n_rec
    stats["records_not_in_passage_ids"] = n_missing
    stats["articles"] = len(articles)

    with open(out / "title_id.txt", "w", encoding="utf-8") as fid, \
         open(out / "title_text.txt", "w", encoding="utf-8") as ftx, \
         open(out / "positives.tsv", "w", encoding="utf-8") as fpos, \
         open(out / "passage_article.tsv", "w", encoding="utf-8") as fpa:
        for i, (key, art) in enumerate(articles.items()):
            split = "dev" if in_dev(key, a.dev_pct) else "train"
            for pid in art["pids"]:
                fpa.write(f"{pid}\t{key}\t{split}\n")
            t = art["title"]
            if len(t) < a.min_title_chars:
                stats["dropped_short_title"] += 1
                continue
            if title_count[t.lower()] > 1:
                stats["dropped_duplicate_title"] += 1
                continue
            qid = f"q{i}"
            fid.write(qid + "\n")
            ftx.write(t + "\n")
            stats[f"queries_{split}"] += 1
            for pid in art["pids"][: a.max_pos]:
                fpos.write(f"{qid}\t{pid}\t{split}\n")
                stats[f"positives_{split}"] += 1

    with open(out / "build_stats.txt", "w") as f:
        for k in sorted(stats):
            line = f"{k}: {stats[k]}"
            print(line)
            f.write(line + "\n")
    print(f"Wrote {out}/title_text.txt -> parse it with MorphoKIN (one line in, one line out).")


if __name__ == "__main__":
    main()