#!/bin/bash
# Queue the W-Kin KinyaColBERT experiment as two Slurm jobs; the second starts only if the first succeeded.
#   job 1  finetune.sbatch : fine-tune (resumes; ranking and triples are reused if already built)        [1 GPU]
#   job 2  evaluation      : a. retrieval with the new checkpoint -> results/retrieval/kinyacolbert-wkin/
#                            b. Gemma 2 + retrieval, nochat, k=1, 5 prompts (your run_eval.sh via run.sbatch)
#                               -> results/raw/rag/kinyacolbert-wkin-k1/
#                            c. compare_runs.py vs the original KinyaColBERT k=1 run and vs Gemma 2 alone [1 GPU]
# Run from anywhere on the access node; it only submits jobs (nothing heavy runs here):
#   bash scripts/kinyacolbert/finetune/submit_wkin_chain.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
WORK=/local/scratch/pcyebuk/data/kinyacolbert/wkin_titles
NEW_MODEL=$WORK/run/kinya_colbert_large_wkin_titles.pt
DEEPKIN_DIR=/local/scratch/pcyebuk/code/ac-ai-models/DeepKIN-AgAI
NAME=kinyacolbert-wkin
mkdir -p logs results/retrieval/$NAME results/analysis

J1=$(sbatch --parsable scripts/kinyacolbert/finetune/finetune.sbatch)
echo "job 1 fine-tune   $J1"

cat > logs/kcb-eval.sh <<EOF
#!/bin/bash
set -euo pipefail
cd $REPO
source /local/scratch/pcyebuk/miniconda/etc/profile.d/conda.sh && conda activate kin-eval
export PYTHONPATH=$DEEPKIN_DIR\${PYTHONPATH:+:\$PYTHONPATH}
echo "== a. retrieval with $NEW_MODEL"
python scripts/kinyacolbert/retrieve_kinyacolbert.py results/retrieval/$NAME/afrimmlu_kin.jsonl --ckpt $NEW_MODEL --force
echo "== b. Gemma 2 + $NAME, k=1, nochat"
RETRIEVER=$NAME RAG_K=1 bash slurm/run.sbatch scripts/run_eval.sh gemma2-27b nochat
echo "== c. comparisons"
echo '===== new (W-Kin) KinyaColBERT k=1  vs  original (agriculture) KinyaColBERT k=1 ====='
python analysis/compare_runs.py --base results/raw/rag/kinyacolbert-k1/gemma2-27b/nochat --base-task afrimmlu_rag_kin \\
  --rag results/raw/rag/$NAME-k1/gemma2-27b/nochat --rag-task afrimmlu_rag_kin
echo
echo '===== new (W-Kin) KinyaColBERT k=1  vs  Gemma 2 alone ====='
python analysis/compare_runs.py --base results/raw/baseline/gemma2-27b/nochat --base-task afrimmlu_direct_kin \\
  --rag results/raw/rag/$NAME-k1/gemma2-27b/nochat --rag-task afrimmlu_rag_kin
echo
echo '===== retriever MRR@10 on held-out W-Kin titles ====='
grep -h RESULT $WORK/run/rank_ag.log $WORK/run/rank_new.log
EOF
chmod +x logs/kcb-eval.sh

J2=$(sbatch --parsable --dependency=afterok:$J1 --job-name=kcb-eval --partition=h100day --time=03:00:00 \
  --gres=gpu:1 --cpus-per-task=8 --mem=96G --output=logs/kcb-eval-%j.out logs/kcb-eval.sh)
echo "job 2 evaluation  $J2"
squeue -u "$USER"
echo "Morning: tail -60 logs/kcb-eval-$J2.out     (if something failed: sacct -j $J1,$J2)"