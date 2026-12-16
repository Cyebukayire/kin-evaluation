"""Step 1 (AfriMGSM): write the AfriMGSM questions as plain text for MorphoKIN, next to the AfriMMLU ones.

Same layout and rules as export_texts.py (one item per line, whitespace collapsed, no empty lines), in KCB_WORK_DIR:
  afrimgsm_query_id.txt      one question ID per line      (afrimgsm-kin-test-0, ...)
  afrimgsm_query_text.txt    the question text (no choices: AfriMGSM is open answer)
  afrimgsm_queries.jsonl     id, split, question: what retrieve_kinyacolbert.py --queries afrimgsm reads
  afrimgsm_export_stats.json counts and checksums

Questions come from the same Hugging Face dataset lm-eval uses (masakhane/afrimgsm, kin), read from the local cache
(offline), so the text matches lm-eval's documents exactly. Only the test split is evaluated.

    python scripts/kinyacolbert/export_afrimgsm_queries.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from kin_eval.paths import get_path  # noqa: E402

SPLITS = ["test"]


def one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset

    out = Path(get_path("KCB_WORK_DIR"))
    out.mkdir(parents=True, exist_ok=True)
    qid, qtext, rows = [], [], []
    for split in SPLITS:
        ds = load_dataset("masakhane/afrimgsm", "kin", split=split)
        for i, d in enumerate(ds):
            text = one_line(d["question"])
            if not text:
                raise ValueError(f"empty question at {split} {i}; MorphoKIN post-processing drops empty lines")
            qid.append(f"afrimgsm-kin-{split}-{i}")
            qtext.append(text)
            rows.append({"id": qid[-1], "split": split, "question": d["question"]})
    if len({r["question"].strip() for r in rows}) != len(rows):
        print("warning: duplicate question texts (the lm-eval task matches passages by question text)")

    (out / "afrimgsm_query_id.txt").write_text("\n".join(qid) + "\n", encoding="utf-8")
    (out / "afrimgsm_query_text.txt").write_text("\n".join(qtext) + "\n", encoding="utf-8")
    with open(out / "afrimgsm_queries.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"queries": len(qid), "splits": SPLITS, "query_text": "question only",
             "outputs_sha256": {n: sha256(out / n) for n in
                                ("afrimgsm_query_id.txt", "afrimgsm_query_text.txt", "afrimgsm_queries.jsonl")}}
    (out / "afrimgsm_export_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
