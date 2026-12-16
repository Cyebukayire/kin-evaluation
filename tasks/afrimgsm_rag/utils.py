"""Retrieval-augmented AfriMGSM prompts (Algorithm 2).

The five templates are IrokoBench's AfriMGSM direct prompts for Kinyarwanda, copied verbatim from
lm-eval 0.4.13 (lm_eval/tasks/afrimgsm/direct/prompt_1..5, afrimgsm_kin_prompt_1..5). The only change is
{context}, placed right before "Question:". Generation settings, answer extraction (flexible-extract) and
scoring are unchanged (_template_yaml), so any difference from the closed-book baseline comes from the passages.

Environment variables:
  AFRIMGSM_RAG_FILE  retrieval file (one JSON line per question, with "question" and "passages"),
                     e.g. results/retrieval/kinyacolbert-wkin/afrimgsm_kin.jsonl
  RAG_K              passages used per question (default 3)
  RAG_HEADER         line before the passages (default "Context:"), as for AfriMMLU
"""
import json
import os

_PASSAGES = None


def _load():
    global _PASSAGES
    if _PASSAGES is None:
        path = os.environ.get("AFRIMGSM_RAG_FILE")
        if not path:
            raise RuntimeError("set AFRIMGSM_RAG_FILE to a retrieval file (see tasks/afrimgsm_rag/utils.py)")
        _PASSAGES = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    _PASSAGES[r["question"].strip()] = r["passages"]
    return _PASSAGES


def _context(doc) -> str:
    k = int(os.environ.get("RAG_K", "3"))
    if k <= 0:
        return ""
    passages = _load().get(doc["question"].strip())
    if passages is None:
        raise KeyError(f"no retrieved passages for question: {doc['question'][:80]!r}")
    lines = [f"[{i}] {p['title']}: {p['text']}" for i, p in enumerate(passages[:k], start=1)]
    header = os.environ.get("RAG_HEADER", "Context:")
    return header + "\n" + "\n".join(lines) + "\n\n"


def process_docs(dataset):
    """Attach the context to every document once, and fail loudly if a question has no passages."""
    # keep_in_memory + no cache: a cached copy could hold passages from another retriever or k
    return dataset.map(lambda doc: {"context": _context(doc)}, keep_in_memory=True, load_from_cache_file=False)


def prompt_1(doc):
    # IrokoBench: '{% if answer is not none %}{{question+"\nAnswer:"}}{% else %}{{"Question: "+question+"\nAnswer:"}}{% endif %}'
    if doc.get("answer") is not None:
        return doc["context"] + doc["question"] + "\nAnswer:"
    return doc["context"] + "Question: " + doc["question"] + "\nAnswer:"


def prompt_2(doc):
    return "Give direct numerical answers for the question provided. \n\n" + doc["context"] + \
        "Question: " + doc["question"] + " \nAnswer: "


def prompt_3(doc):
    return "Solve the following math question \n\n" + doc["context"] + "Question: " + doc["question"] + " \nAnswer: "


def prompt_4(doc):
    return ("Answer the given question with the appropriate numerical value, ensuring that the response is clear "
            "and without any supplementary information. \n\n") + doc["context"] + \
        "Question: " + doc["question"] + " \nAnswer: "


def prompt_5(doc):
    return ("For mathematical questions provided in Kinyarwanda language. Supply the accurate numeric answer to the "
            "provided question. \n\n") + doc["context"] + "Question: " + doc["question"] + " \nAnswer: "
