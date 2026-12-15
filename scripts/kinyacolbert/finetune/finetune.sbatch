#!/bin/bash
#SBATCH --job-name=kcb-ft
#SBATCH --partition=h100day
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/kcb-ft-%j.out
#
# General-domain KinyaColBERT: fine-tune base KinyaBERT on W-Kin title->passage triples.
#   1. rank passages for every title with the original (agriculture) KinyaColBERT -> negatives + baseline MRR
#   2. build triples
#   3. fine-tune with the authors' trainer (DeepKIN-AgAI/deepkin/train/flex_trainer.py), their settings
#   4. MRR@10 of the new model on the held-out dev titles
# Re-submitting the same job resumes training from the last checkpoint.
set -euo pipefail

# ---- Fill these in (same paths your retrieve_kinyacolbert job uses) -------------------------
REPO=/local/scratch/pcyebuk/code/kin-evaluation
DEEPKIN_DIR=/local/scratch/pcyebuk/code/ac-ai-models/DeepKIN-AgAI
AG_MODEL=/local/scratch/pcyebuk/data/kinyacolbert/kinya_colbert_large_rw_ag_retrieval_finetuned_512D.pt
BASE_MODEL=/local/scratch/pcyebuk/data/kinyacolbert/kinyabert_large_pretrained.pt
PASSAGE_IDS=/local/scratch/pcyebuk/data/kinyacolbert/wiki_kinnews_afrimmlu/corpus_passage_id.txt
PASSAGE_TEXT=/local/scratch/pcyebuk/data/kinyacolbert/wiki_kinnews_afrimmlu/parsed_corpus_passage_text.txt
WORK=/local/scratch/pcyebuk/data/kinyacolbert/wkin_titles
# Activate the same environment as your retrieve_kinyacolbert job, e.g.:
source /local/scratch/pcyebuk/miniconda/etc/profile.d/conda.sh && conda activate kin-eval
# ---------------------------------------------------------------------------------------------

EPOCHS=${EPOCHS:-2}
BS=32; ACC=4; CKPT=50          # authors: batch 32, accumulation 4, lr 1e-5, cosine, 512-dim
FT=$REPO/scripts/kinyacolbert/finetune
OUT=$WORK/run
mkdir -p "$OUT" "$REPO/logs"
for v in DEEPKIN_DIR AG_MODEL BASE_MODEL PASSAGE_IDS PASSAGE_TEXT WORK; do
  [ -n "${!v}" ] || { echo "Set $v at the top of this script"; exit 1; }
done
[ -s "$WORK/parsed_title_text.txt" ] || { echo "Missing $WORK/parsed_title_text.txt (parse title_text.txt first)"; exit 1; }
export PYTHONPATH="$DEEPKIN_DIR${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=name,memory.total --format=csv
{ echo "date=$(date -Is)"; echo "git=$(git -C "$REPO" rev-parse --short HEAD)"; echo "ag_model=$AG_MODEL";
  echo "base_model=$BASE_MODEL"; echo "epochs=$EPOCHS bs=$BS acc=$ACC";
  md5sum "$WORK/positives.tsv" "$WORK/parsed_title_text.txt" "$FT"/*.py; } > "$OUT/versions.txt"

# 1. Original model: negatives for all titles + baseline MRR on dev titles
if [ ! -s "$OUT/ranks_ag.tsv" ]; then
  python "$FT/colbert_rank.py" --model "$AG_MODEL" \
    --passage-ids "$PASSAGE_IDS" --passage-text "$PASSAGE_TEXT" \
    --query-ids "$WORK/title_id.txt" --query-text "$WORK/parsed_title_text.txt" \
    --positives "$WORK/positives.tsv" --out "$OUT/ranks_ag.tsv" | tee "$OUT/rank_ag.log"
fi

# 2. Triples
if [ ! -s "$OUT/train_triples.tsv" ]; then
  python "$FT/make_triples.py" --ranks "$OUT/ranks_ag.tsv" --positives "$WORK/positives.tsv" \
    --passage-article "$WORK/passage_article.tsv" \
    --query-ids "$WORK/title_id.txt" --query-text "$WORK/parsed_title_text.txt" \
    --passage-ids "$PASSAGE_IDS" --passage-text "$PASSAGE_TEXT" --out "$OUT"
fi

# 3. Fine-tune (authors' trainer and settings; only data, length and save path are ours)
NTRAIN=$(wc -l < "$OUT/train_triples.tsv")
ITERS=$(( (EPOCHS * NTRAIN + BS*ACC - 1) / (BS*ACC) ))
ITERS=$(( (ITERS + CKPT - 1) / CKPT * CKPT ))
WARM=$(( ITERS / 16 > 50 ? ITERS / 16 : 50 ))
echo "train triples=$NTRAIN iters=$ITERS warmup=$WARM" | tee -a "$OUT/versions.txt"
NEW_MODEL=$OUT/kinya_colbert_large_wkin_titles.pt
cd "$DEEPKIN_DIR"
python3 "$FT/train_kinyacolbert.py" \
  --model_variant="kinya_colbert:large" --colbert_embedding_dim=512 \
  --gpus=1 --batch_size=$BS --accumulation_steps=$ACC \
  --dataloader_num_workers=4 --dataloader_persistent_workers=True --dataloader_pin_memory=True \
  --use_ddp=False --use_mtl_optimizer=False \
  --warmup_iter=$WARM --peak_lr=1e-5 --lr_decay_style="cosine" --num_iters=$ITERS \
  --dataset_max_seq_len=512 --use_iterable_dataset=False \
  --train_log_steps=10 --checkpoint_steps=$CKPT --validation_steps=1000000 \
  --pretrained_bert_model_file="$BASE_MODEL" \
  --qa_train_query_id="$OUT/queries.id" --qa_train_query_text="$OUT/parsed_queries.txt" \
  --qa_train_passage_id="$OUT/passages.id" --qa_train_passage_text="$OUT/parsed_passages.txt" \
  --qa_train_qpn_triples="$OUT/train_triples.tsv" \
  --qa_dev_query_id="$OUT/queries.id" --qa_dev_query_text="$OUT/parsed_queries.txt" \
  --qa_dev_passage_id="$OUT/passages.id" --qa_dev_passage_text="$OUT/parsed_passages.txt" \
  --qa_dev_qpn_triples="$OUT/dev_triples.tsv" \
  --load_saved_model=True --model_save_path="$NEW_MODEL" 2>&1 | tee -a "$OUT/train.log"
cd "$REPO"

# 4. New model on the held-out dev titles (final checkpoint, and best-validation-loss checkpoint)
for M in "$NEW_MODEL" "${NEW_MODEL}_best_valid_loss.pt"; do
  [ -s "$M" ] || continue
  python "$FT/colbert_rank.py" --model "$M" \
    --passage-ids "$PASSAGE_IDS" --passage-text "$PASSAGE_TEXT" \
    --query-ids "$WORK/title_id.txt" --query-text "$WORK/parsed_title_text.txt" \
    --positives "$WORK/positives.tsv" --only-split dev --out "$OUT/ranks_dev_$(basename "$M" .pt).tsv" \
    | tee -a "$OUT/rank_new.log"
done
echo "=== MRR on held-out titles ==="
grep -h RESULT "$OUT/rank_ag.log" "$OUT/rank_new.log"
