#!/usr/bin/env python3
"""Rank W-Kin passages for each query with a KinyaColBERT checkpoint.

Scoring follows the authors' evaluation script
(DeepKIN-AgAI/scripts/eval/colbert/agai_eval_kinya_col_bert_mrr.py):
embeddings are standardized with the mean/std of all passage (or query) token
vectors, L2-normalized, and scored with MaxSim summed over query tokens.
Passages are embedded one at a time, as in their script. Only the ranking is
batched on the GPU, which does not change the scores.

Outputs
  --out ranks.tsv : qid <TAB> pid1,pid2,...  (top-k, best first)
  prints MRR@10 and Recall@{1,10,30} for queries in --positives with split == --mrr-split

Usage (needs DeepKIN-AgAI on PYTHONPATH, like retrieve_kinyacolbert.py)
  python colbert_rank.py --model ckpt.pt --passage-ids P.ids --passage-text parsed_P.txt \
      --query-ids title_id.txt --query-text parsed_title_text.txt \
      --positives positives.tsv --out ranks.tsv [--only-split dev]
"""
import argparse
import sys
import time

import torch
import torch.nn.functional as F


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def standardize_normalize(tensors, chunk=4096):
    """Authors: X = normalize((X - mean) / std) with mean/std over all token vectors (std unbiased)."""
    d = tensors[0].size(-1)
    s = torch.zeros(d, dtype=torch.float64, device=tensors[0].device)
    ss = torch.zeros_like(s)
    n = 0
    for t in tensors:
        t64 = t.double()
        s += t64.sum(0)
        ss += (t64 * t64).sum(0)
        n += t.size(0)
    mean = s / n
    std = ((ss - n * mean * mean) / (n - 1)).clamp_min(0).sqrt()
    mean, std = mean.float(), std.float()
    return [F.normalize((t - mean) / std, p=2, dim=-1) for t in tensors]


def pack(tensors, dtype=torch.float32):
    """Pad a list of (L,d) tensors to (N,Lmax,d) plus a validity mask (N,Lmax)."""
    L = max(t.size(0) for t in tensors)
    d = tensors[0].size(1)
    X = torch.zeros(len(tensors), L, d, dtype=dtype, device=tensors[0].device)
    M = torch.zeros(len(tensors), L, dtype=torch.bool, device=tensors[0].device)
    for i, t in enumerate(tensors):
        X[i, : t.size(0)] = t.to(dtype)
        M[i, : t.size(0)] = True
    return X, M


@torch.no_grad()
def rank_all(Qs, Ds, topk, exclude=None, q_batch=32, d_chunk=1024):
    """Qs, Ds: lists of standardized+normalized (L,d) tensors.
    Score(q,d) = sum_i max_j <q_i, d_j>  (padding of d masked to -inf; padding of q contributes 0).
    exclude: optional bool tensor (num_docs,) of passages never returned.
    Returns (scores, indices) of shape (num_q, topk)."""
    # Sort docs by length so each chunk pads little.
    order = sorted(range(len(Ds)), key=lambda i: Ds[i].size(0))
    chunks = []
    for s in range(0, len(order), d_chunk):
        idx = order[s : s + d_chunk]
        X, M = pack([Ds[i] for i in idx])
        chunks.append((torch.tensor(idx, device=X.device), X, M))
    all_s, all_i = [], []
    for qs in range(0, len(Qs), q_batch):
        Q, _ = pack(Qs[qs : qs + q_batch])  # zero rows for padding -> contribute 0 to the sum
        best_s = torch.full((Q.size(0), topk), -float("inf"), device=Q.device)
        best_i = torch.full((Q.size(0), topk), -1, dtype=torch.long, device=Q.device)
        for idx, X, M in chunks:
            S = torch.einsum("qid,cjd->qcij", Q, X)
            S = S.masked_fill(~M[None, :, None, :], -float("inf"))
            sc = S.max(-1).values
            sc = torch.where(torch.isinf(sc), torch.zeros_like(sc), sc).sum(-1)  # (q, c)
            if exclude is not None:
                sc = sc.masked_fill(exclude[idx][None, :], -float("inf"))
            cs = torch.cat([best_s, sc], 1)
            ci = torch.cat([best_i, idx[None, :].expand(Q.size(0), -1)], 1)
            k = min(topk, cs.size(1))
            v, p = cs.topk(k, dim=1)
            best_s, best_i = v, ci.gather(1, p)
        all_s.append(best_s.cpu())
        all_i.append(best_i.cpu())
    return torch.cat(all_s), torch.cat(all_i)


def embed(model, texts, seq_type, ParsedFlexSentence, label):
    out = []
    t0 = time.time()
    for n, txt in enumerate(texts):
        sent = ParsedFlexSentence(txt)
        sent.trim(508)
        D = model.get_colbert_embeddings([sent], seq_type)
        out.append(D.view(-1, D.size(-1)).float())
        if n % 5000 == 0:
            print(f"  {label}: {n}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--passage-ids", required=True)
    ap.add_argument("--passage-text", required=True, help="MorphoKIN-parsed passages, line-aligned")
    ap.add_argument("--query-ids", required=True)
    ap.add_argument("--query-text", required=True, help="MorphoKIN-parsed queries, line-aligned")
    ap.add_argument("--positives", help="qid<TAB>pid<TAB>split, for MRR and for --only-split")
    ap.add_argument("--only-split", help="rank only queries of this split (e.g. dev)")
    ap.add_argument("--mrr-split", default="dev")
    ap.add_argument("--exclude-split", help="never return passages of this split (needs --passage-article)")
    ap.add_argument("--passage-article", help="pid<TAB>article<TAB>split")
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    from deepkin.clib.libkinlp.kinlpy import ParsedFlexSentence
    from deepkin.data.morpho_qa_triple_data import DOCUMENT_TYPE_ID, QUESTION_TYPE_ID
    from deepkin.models.kinyabert import KinyaColBERT

    pids, ptxt = read_lines(a.passage_ids), read_lines(a.passage_text)
    qids, qtxt = read_lines(a.query_ids), read_lines(a.query_text)
    if len(pids) != len(ptxt) or len(qids) != len(qtxt):
        sys.exit(f"Line counts differ: passages {len(pids)}/{len(ptxt)}, queries {len(qids)}/{len(qtxt)}")
    keep = [i for i, t in enumerate(qtxt) if t.strip()]
    if len(keep) < len(qids):
        print(f"Skipping {len(qids) - len(keep)} queries with an empty parse")
    qids, qtxt = [qids[i] for i in keep], [qtxt[i] for i in keep]
    keep = [i for i, t in enumerate(ptxt) if t.strip()]
    if len(keep) < len(pids):
        print(f"Skipping {len(pids) - len(keep)} passages with an empty parse")
    pids, ptxt = [pids[i] for i in keep], [ptxt[i] for i in keep]

    pos, qsplit = {}, {}
    if a.positives:
        for l in read_lines(a.positives):
            q, p, s = l.split("\t")
            pos.setdefault(q, set()).add(p)
            qsplit[q] = s

    torch.backends.cuda.matmul.allow_tf32 = False  # keep exact fp32 scores, as in the authors' script
    device = torch.device(a.device)
    model = KinyaColBERT.from_pretrained(device, a.model)
    model.float()
    model.eval()

    with torch.no_grad():
        print("Embedding passages ...", flush=True)
        D = standardize_normalize(embed(model, ptxt, DOCUMENT_TYPE_ID, ParsedFlexSentence, "passages"))
        # Query statistics use all queries, as in the authors' script; ranking may use a subset.
        print("Embedding queries ...", flush=True)
        Q = standardize_normalize(embed(model, qtxt, QUESTION_TYPE_ID, ParsedFlexSentence, "queries"))

    sel = list(range(len(qids)))
    if a.only_split:
        sel = [i for i in sel if qsplit.get(qids[i]) == a.only_split]
    exclude = None
    if a.exclude_split:
        if not a.passage_article:
            sys.exit("--exclude-split needs --passage-article")
        bad = {l.split("\t")[0] for l in read_lines(a.passage_article) if l.split("\t")[2] == a.exclude_split}
        exclude = torch.tensor([p in bad for p in pids], device=device)
    print(f"Ranking {len(sel)} queries against {len(pids)} passages ...", flush=True)
    _, idx = rank_all([Q[i] for i in sel], D, a.topk, exclude=exclude)

    rr, r1, r10, r30, n = 0.0, 0, 0, 0, 0
    with open(a.out, "w", encoding="utf-8") as f:
        for row, qi in enumerate(sel):
            top = [pids[j] for j in idx[row].tolist() if j >= 0]
            f.write(qids[qi] + "\t" + ",".join(top) + "\n")
            q = qids[qi]
            if q in pos and qsplit.get(q) == a.mrr_split:
                n += 1
                hits = [r for r, p in enumerate(top) if p in pos[q]]
                if hits:
                    rr += 1.0 / (hits[0] + 1) if hits[0] < 10 else 0.0
                    r1 += hits[0] < 1
                    r10 += hits[0] < 10
                    r30 += hits[0] < 30
    if n:
        print(f"RESULT model={a.model} split={a.mrr_split} queries={n} "
              f"MRR@10={100 * rr / n:.1f} R@1={100 * r1 / n:.1f} R@10={100 * r10 / n:.1f} R@30={100 * r30 / n:.1f}",
              flush=True)
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()