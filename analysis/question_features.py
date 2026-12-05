"""Step 0 of the performance analysis: one table with a row per (model, task, question), Kinyarwanda, nochat.

Each row holds how often the model got the question right over the 5 IrokoBench prompts, and properties of
the question and of the answers, all computed automatically:

  AfriMMLU: subject; question length; correct-option and chosen-option length (words); whether the chosen
            option is the shortest/longest; negation in the question; numbers in question/options;
            MorphoKIN affixes per word; subword tokens per word (this model's tokenizer)
  AfriMGSM: question length; numbers in the question (proxy for solution steps); length of the generated
            answer; subword tokens per word

Analyses 1-3 (right vs wrong, model vs model, subjects) all read this one table.

Samples are read from results/raw/baseline/<model>/nochat/; if a model has none there (gpt-oss-20b, whose
first run lost its logs), from the newest results/raw/baseline/rerun-*/<model>/nochat/. The folder used is
written to the `source` column and printed.

    python analysis/question_features.py                       # all models with samples
    python analysis/question_features.py --check-negation      # print flagged questions for a manual check
    python analysis/question_features.py --no-tokenizers       # skip tokens-per-word (no model files needed)
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw" / "baseline"
OUT = ROOT / "results" / "analysis" / "question_features_kin.csv"
sys.path.insert(0, str(ROOT / "src"))

MODELS = {  # folder -> Hugging Face id (for the tokenizer)
    "gemma2-27b": "google/gemma-2-27b-it",
    "gemma4-31b": "google/gemma-4-31B-it",
    "qwen38-27b": "Qwen/Qwen3.8-27B",
    "gptoss-20b": "openai/gpt-oss-20b",
    "gptoss-120b": "openai/gpt-oss-120b",
}
DEFAULT_MODELS = ["gemma2-27b", "qwen38-27b", "gptoss-20b", "gptoss-120b"]  # Gemma 4 left out (default settings under review)
TASK_RE = re.compile(r"samples_(afrimmlu|afrimgsm)(?:_direct)?_kin_prompt_(\d)_")
MGSM_FILTER = "flexible-extract"

# Kinyarwanda negation, heuristic: nti-/si- verb prefixes, nta/ntabwo, and the relative/subjunctive -ta- (kitari,
# batari, utari ...). Checked by hand with --check-negation before use.
NEG_RE = re.compile(r"^(nti\w+|nta|ntabwo|ntacyo|ntawe|ntaho|ntakintu|si|sicyo|sibyo|\w{1,4}tari\w*|\w{1,4}tazi\w*|\w{1,4}tagira\w*)$")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.lower())


def as_list(x):
    if isinstance(x, list):
        return x
    try:
        return list(ast.literal_eval(x))
    except (ValueError, SyntaxError):
        return [p.strip("'\" ") for p in str(x).strip("[]").split("', '")]


def find_sample_dir(model: str) -> Path | None:
    main = RAW / model / "nochat"
    if glob.glob(str(main / "*" / "samples_*_kin_prompt_*.jsonl.gz")):
        return main
    reruns = sorted(RAW.glob(f"rerun-*/{model}/nochat"))
    for d in reversed(reruns):
        if glob.glob(str(d / "*" / "samples_*_kin_prompt_*.jsonl.gz")):
            return d
    return None


def load_samples(sample_dir: Path) -> dict:
    """runs[task][prompt][doc_id] = raw sample record."""
    runs = defaultdict(dict)
    for f in sorted(glob.glob(str(sample_dir / "*" / "samples_*_kin_prompt_*.jsonl.gz"))):
        m = TASK_RE.search(Path(f).name)
        if not m:
            continue
        task, prompt = m.group(1), int(m.group(2))
        recs = {}
        for line in gzip.open(f, "rt", encoding="utf-8"):
            s = json.loads(line)
            if task == "afrimgsm" and s.get("filter", MGSM_FILTER) != MGSM_FILTER:
                continue
            recs[s["doc_id"]] = s
        runs[task][prompt] = recs
    return runs


def mmlu_pred(s: dict) -> int:
    lls = [float(r[0]) for r in s["filtered_resps"]]
    return max(range(len(lls)), key=lls.__getitem__)


def correct(task: str, s: dict) -> bool:
    return float(s.get("acc" if task == "afrimmlu" else "exact_match", 0)) == 1.0


def load_morphology() -> dict:
    """question text prefix -> mean affixes per word, from our MorphoKIN parse of the AfriMMLU queries."""
    try:
        from kin_eval.paths import get_path
        work = Path(get_path("KCB_WORK_DIR"))
    except Exception as e:  # noqa: BLE001
        print(f"  (no MorphoKIN parses: {e})")
        return {}
    ids_f, txt_f = work / "afrimmlu_query_id.txt", work / "parsed_afrimmlu_query_text.txt"
    if not (ids_f.exists() and txt_f.exists()):
        print(f"  (no MorphoKIN parses in {work})")
        return {}
    out = {}
    for qid, line in zip(open(ids_f, encoding="utf-8").read().splitlines(),
                         open(txt_f, encoding="utf-8").read().splitlines()):
        if "-test-" not in qid:
            continue
        affixes, n = 0, 0
        for tok in line.split("\t"):
            ids = tok.split(" ", 1)[0].split(",")
            if len(ids) < 6 or not all(x.lstrip("-").isdigit() for x in ids):
                continue
            ids = [int(x) for x in ids]
            n_extra = ids[4]
            n_affix = ids[5 + n_extra] if len(ids) > 5 + n_extra else 0
            affixes += n_affix
            n += 1
        first = next((t.split(" ", 1)[1].lower() for t in line.split("\t") if " " in t), "")
        out[int(qid.rsplit("-", 1)[1])] = (round(affixes / n, 3) if n else None, first)
    return out


def load_tokenizer(model: str):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODELS[model])
    except Exception as e:  # noqa: BLE001
        print(f"  (no tokenizer for {model}: {type(e).__name__})")
        return None


def tokens_per_word(tok, text: str):
    w = words(text)
    if tok is None or not w:
        return None
    return round(len(tok(text, add_special_tokens=False)["input_ids"]) / len(w), 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--no-tokenizers", action="store_true")
    ap.add_argument("--check-negation", action="store_true", help="print flagged / unflagged questions and stop")
    args = ap.parse_args()

    morph = load_morphology()
    rows, sources = [], {}
    first_questions = None
    for model in args.models:
        d = find_sample_dir(model)
        if d is None:
            print(f"skip {model}: no Kinyarwanda nochat samples found")
            continue
        sources[model] = str(d.relative_to(ROOT))
        runs = load_samples(d)
        tok = None if args.no_tokenizers else load_tokenizer(model)
        for task in ("afrimmlu", "afrimgsm"):
            prompts = runs.get(task, {})
            if sorted(prompts) != [1, 2, 3, 4, 5]:
                print(f"skip {model} {task}: prompts {sorted(prompts)}")
                continue
            ids = sorted(prompts[1])
            for p in prompts:
                assert sorted(prompts[p]) == ids, f"{model} {task}: prompt {p} has different questions"
            for i in ids:
                s1 = prompts[1][i]
                doc = s1["doc"]
                q = doc["question"]
                k = sum(correct(task, prompts[p][i]) for p in prompts)
                row = {"model": model, "task": task, "doc_id": i, "k_of_5": k, "mean_correct": round(k / 5, 3),
                       "q_words": len(words(q)), "q_numbers": len(NUM_RE.findall(q)),
                       "q_tokens_per_word": tokens_per_word(tok, q), "source": sources[model]}
                if task == "afrimmlu":
                    choices = as_list(doc["choices"])
                    gold = int(s1["target"]) if str(s1["target"]).isdigit() else "ABCD".index(str(doc["answer"]).strip())
                    clen = [len(words(c)) for c in choices]
                    preds = [mmlu_pred(prompts[p][i]) for p in sorted(prompts)]
                    row |= {"subject": doc.get("subject"),
                            "negation": int(any(NEG_RE.match(w) for w in words(q))),
                            "opt_numbers": sum(len(NUM_RE.findall(c)) for c in choices),
                            "gold_opt_words": clen[gold],
                            "gold_is_shortest": int(clen[gold] == min(clen)),
                            "gold_is_longest": int(clen[gold] == max(clen)),
                            "chose_shortest_k_of_5": sum(clen[x] == min(clen) for x in preds),
                            "chose_longest_k_of_5": sum(clen[x] == max(clen) for x in preds),
                            "chosen_opt_words_mean": round(sum(clen[x] for x in preds) / 5, 2),
                            "affixes_per_word": morph.get(i, (None, ""))[0],
                            "morph_first_word_match": int(bool(words(q)) and morph.get(i, (None, ""))[1] == words(q)[0]) if morph else None,
                            "question": q, "gold": "ABCD"[gold]}
                else:
                    outs = [prompts[p][i]["resps"][0][0] if prompts[p][i].get("resps") else "" for p in sorted(prompts)]
                    row |= {"subject": "math_word_problem",
                            "answer_words_mean": round(sum(len(words(o)) for o in outs) / 5, 1),
                            "question": q, "gold": str(s1["target"]).strip()}
                rows.append(row)
        print(f"{model}: samples from {sources[model]}")

    if args.check_negation:
        mm = {}
        for r in rows:
            if r["task"] == "afrimmlu":
                mm.setdefault(r["doc_id"], r)
        flagged = [r for r in mm.values() if r["negation"]]
        print(f"\nnegation flagged in {len(flagged)} of {len(mm)} AfriMMLU questions. First 15 flagged:")
        for r in flagged[:15]:
            hits = [w for w in words(r["question"]) if NEG_RE.match(w)]
            print(f"  [{', '.join(hits)}] {r['question'][:110]}")
        print("\nFirst 10 NOT flagged (check none is a negation question):")
        for r in [r for r in mm.values() if not r["negation"]][:10]:
            print(f"  {r['question'][:110]}")
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    mm = [r for r in rows if r["task"] == "afrimmlu"]
    n_morph = sum(1 for r in mm if r.get("affixes_per_word") is not None)
    match = sum(1 for r in mm if r.get("morph_first_word_match"))
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} rows; morphology for {n_morph} of {len(mm)} AfriMMLU rows")
    if morph:
        print(f"check: parsed question's first word matches the sample's first word in {match} of {len(mm)} rows "
              "(should be close to all; if not, the question order differs and morphology must not be used)")


if __name__ == "__main__":
    main()
