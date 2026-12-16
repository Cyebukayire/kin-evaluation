#!/bin/bash
# Run a retriever's passages (k=1, AfriMMLU kin) with several models, chat and nochat,
# as ONE Slurm job on one GPU (runs one after another; stays under the per-user job limit).
# Reuses results/retrieval/kinyacolbert-wkin/afrimmlu_kin.jsonl (retrieval does not depend on the LLM).
# After each run: compare_runs.py vs the same model's no-retrieval baseline and, if it exists, vs its
# original (agriculture) KinyaColBERT k=1 run. A failed run is reported and the job moves on.
#   bash scripts/kinyacolbert/finetune/submit_wkin_models.sh            # default list below
#   RUNS="qwen38-27b:chat" bash scripts/kinyacolbert/finetune/submit_wkin_models.sh   # custom list
#   RETR=kinyacolbert RUNS="gemma2-27b:chat ..." bash ...   # original (agriculture) KinyaColBERT instead
# RETR = folder under results/retrieval/ (default kinyacolbert-wkin); results go to results/raw/rag/$RETR-k1/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
NAME=${RETR:-kinyacolbert-wkin}
RUNS=${RUNS:-"gemma2-27b:chat qwen38-27b:nochat qwen38-27b:chat gptoss-20b:nochat gptoss-20b:chat gptoss-120b:nochat gptoss-120b:chat"}
[ -s results/retrieval/$NAME/afrimmlu_kin.jsonl ] || { echo "missing results/retrieval/$NAME/afrimmlu_kin.jsonl"; exit 1; }
mkdir -p logs results/analysis

cat > logs/rag-$NAME.sh <<EOF
#!/bin/bash
set -uo pipefail
cd $REPO
source /local/scratch/pcyebuk/miniconda/etc/profile.d/conda.sh && conda activate kin-eval
SUMMARY=()
find_dir() {   # first folder under results/raw matching the pattern that holds sample logs for the task
  local task=\$1; shift
  for d in "\$@"; do
    [ -d "\$d" ] && find "\$d" -name "samples_\${task}_prompt_1_*.jsonl*" 2>/dev/null | grep -q . && { echo "\$d"; return; }
  done
}
for R in $RUNS; do
  M=\${R%%:*}; F=\${R##*:}
  echo; echo "################ \$M \$F ################"
  if RETRIEVER=$NAME RAG_K=1 bash slurm/run.sbatch scripts/run_eval.sh \$M \$F; then
    SUMMARY+=("\$M \$F: run OK")
  else
    SUMMARY+=("\$M \$F: RUN FAILED"); continue
  fi
  NEW=results/raw/rag/$NAME-k1/\$M/\$F
  BASE=\$(find_dir afrimmlu_direct_kin results/raw/baseline/\$M/\$F results/raw/baseline/rerun-*/\$M/\$F)
  OLD=""; [ "$NAME" != kinyacolbert ] && OLD=\$(find_dir afrimmlu_rag_kin results/raw/rag/kinyacolbert-k1/\$M/\$F)
  if [ -n "\$BASE" ]; then
    echo "===== \$M \$F: $NAME k=1 vs no retrieval (\$BASE) ====="
    python analysis/compare_runs.py --base "\$BASE" --base-task afrimmlu_direct_kin --rag "\$NEW" --rag-task afrimmlu_rag_kin \
      || echo "(comparison failed)"
  else echo "(no no-retrieval baseline with sample logs for \$M \$F)"; fi
  if [ -n "\$OLD" ]; then
    echo "===== \$M \$F: $NAME vs original KinyaColBERT k=1 (\$OLD) ====="
    python analysis/compare_runs.py --base "\$OLD" --base-task afrimmlu_rag_kin --rag "\$NEW" --rag-task afrimmlu_rag_kin \
      || echo "(comparison failed)"
  elif [ "$NAME" != kinyacolbert ]; then echo "(no original KinyaColBERT k=1 run for \$M \$F)"; fi
done
echo; echo "================ SUMMARY ================"
printf '%s\n' "\${SUMMARY[@]}"
EOF
chmod +x logs/rag-$NAME.sh

J=$(sbatch --parsable --job-name=rag-$NAME --partition=h100day --time=16:00:00 \
  --gres=gpu:1 --cpus-per-task=8 --mem=96G --output=logs/rag-$NAME-%j.out logs/rag-$NAME.sh)
echo "submitted job $J  ($RUNS)"
squeue -u "$USER"
echo "Later: grep -E '^####|^prompt|^ +[1-5] |^across|SUMMARY|run OK|FAILED|no-retrieval|original' logs/rag-$NAME-$J.out"