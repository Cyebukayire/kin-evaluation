# kin-evaluation

Evaluating open LLMs on Kinyarwanda question answering (IrokoBench AfriMMLU
and AfriMGSM), with and without retrieved passages (BM25 and KinyaColBERT).

## Setup

Python 3.15, one GPU (we used an H100 80 GB), Slurm.

```bash
conda create -n kin-eval python=3.15 && conda activate kin-eval
pip install lm_eval==0.4.13 transformers==5.22.2 torch==2.14.1 accelerate==1.15.0 kernels==0.17.2 \
    rank_bm25 progressbar2==4.5.0 typed-argument-parser==1.11.0 matplotlib openpyxl
```

All paths to data and models outside this repo are in `configs/paths.env`. Put your own paths in
`configs/paths.local.env` (not committed), then check them:

```bash
bash scripts/check_paths.sh
```

Not included in this repo:
- KINNEWS (copyright): download the train split yourself.
- MorphoKIN and its license: request from the KINLP team.
- KinyaColBERT code and model: [c4ir-rw/ac-ai-models](https://github.com/c4ir-rw/ac-ai-models) (`DeepKIN-AgAI`).

## 1. Baselines

```bash
sbatch --partition=h100day slurm/run.sbatch scripts/run_eval.sh gemma2-27b nochat            # Kinyarwanda
EVAL_LANG=eng sbatch --partition=h100day slurm/run.sbatch scripts/run_eval.sh gemma2-27b nochat
```

Models: `gemma2-27b`, `gemma4-31b`, `qwen38-27b`, `gptoss-20b`, `gptoss-120b`.
Use `chat` instead of `nochat` to apply the model's chat template.
Results go to `results/raw/baseline/<model>/<mode>/` (`summary.txt` has the scores).

## 2. Retrieval corpus

```bash
source configs/paths.env
python scripts/rag/build_corpus.py --wiki $WIKI_DIR --kinnews $KINNEWS_TRAIN --out $CORPUS_DIR
```

## 3. Retrieval

BM25:
```bash
python scripts/rag/retrieve_bm25.py $CORPUS_DIR/passages.jsonl results/retrieval/bm25/afrimmlu_kin.jsonl
```

KinyaColBERT (texts are first analyzed with MorphoKIN):
```bash
python scripts/kinyacolbert/export_texts.py
bash scripts/kinyacolbert/parse_morphokin.sh $KCB_WORK_DIR corpus_passage_text.txt 16
bash scripts/kinyacolbert/parse_morphokin.sh $KCB_WORK_DIR afrimmlu_query_text.txt 16
sbatch --partition=h100hour --time=01:00:00 --gres=gpu:1 --mem 64G --wrap \
    "python scripts/kinyacolbert/retrieve_kinyacolbert.py results/retrieval/kinyacolbert/afrimmlu_kin.jsonl"
```

## 4. Retrieval-augmented runs (Gemma 2, AfriMMLU)

```bash
RETRIEVER=bm25 RAG_K=3 sbatch --partition=h100hour --time=01:00:00 slurm/run.sbatch scripts/run_eval.sh gemma2-27b nochat
```

Change `RETRIEVER` (`bm25`, `kinyacolbert`) and `RAG_K` (`1`, `3`). Add
`RAG_SKIP_SUBJECTS=elementary_mathematics` to turn retrieval off for math.
Results go to `results/raw/rag/<retriever>-k<k>/`.

## 5. Analysis and figures

```bash
python analysis/error_analysis.py --models gemma2-27b gemma4-31b qwen38-27b
python analysis/robust_and_rag.py --models gemma2-27b gemma4-31b qwen38-27b
python analysis/make_figures.py
```

Tables go to `results/analysis/`, figures to `results/figures/`.

## Notes

- Runs are offline. Each run saves its package versions and git commit in `versions.txt`.
- `run_eval.sh` will not overwrite existing results. Use `FORCE=1` to rerun.
- Our changes: `docs/experiment_log.md`.