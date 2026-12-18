#!/bin/bash
# Gemma 4 31B with retrieval (Kinyarwanda, k=1): AfriMMLU and AfriMGSM x original and W-Kin KinyaColBERT x nochat/chat,
# as ONE Slurm GPU job (8 runs, one after another). Same settings as the other models' retrieval runs.
# Waits for the AfriMGSM question parse (job given as AFTER=<jobid>, or none if already parsed).
# AfriMGSM retrieval files are made here if another job has not made them yet (retrieval does not depend on the LLM).
#   AFTER=24599 bash scripts/kinyacolbert/submit_gemma4_rag.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
set -a; source configs/paths.env; [ -f configs/paths.local.env ] && source configs/paths.local.env; set +a
WKIN_CKPT=/local/scratch/pcyebuk/data/kinyacolbert/wkin_titles/run/kinya_colbert_large_wkin_titles.pt
ENV="source /local/scratch/pcyebuk/miniconda/etc/profile.d/conda.sh && conda activate kin-eval"
for f in results/retrieval/kinyacolbert/afrimmlu_kin.jsonl results/retrieval/kinyacolbert-wkin/afrimmlu_kin.jsonl \
         tasks/afrimgsm_rag/utils.py "$WKIN_CKPT"; do
  [ -s "$f" ] || { echo "missing $f"; exit 1; }
done
mkdir -p logs results/analysis

cat > logs/gemma4-rag.sh <<EOF
#!/bin/bash
set -uo pipefail
cd $REPO
$ENV
export PYTHONPATH=$DEEPKIN_AGAI\${PYTHONPATH:+:\$PYTHONPATH}
M=gemma4-31b
ckpt() { if [ "\$1" = kinyacolbert-wkin ]; then echo $WKIN_CKPT; else echo $KINYACOLBERT_CKPT; fi; }
[ -s "$KCB_WORK_DIR/parsed_afrimgsm_query_text.txt" ] || { echo "AfriMGSM questions not parsed yet"; exit 1; }
for R in kinyacolbert kinyacolbert-wkin; do
  F=results/retrieval/\$R/afrimgsm_kin.jsonl
  if [ -s "\$F" ]; then echo "== AfriMGSM retrieval \$R: exists"; continue; fi
  echo "== AfriMGSM retrieval \$R"
  python scripts/kinyacolbert/retrieve_kinyacolbert.py "\$F" --queries afrimgsm --splits test --ckpt "\$(ckpt \$R)" --force \
    || { echo "RETRIEVAL FAILED for \$R"; exit 1; }
done
SUMMARY=()
for BENCH in afrimmlu afrimgsm; do
  if [ \$BENCH = afrimmlu ]; then BASETASK=afrimmlu_direct_kin; SUB=""; else BASETASK=afrimgsm_kin; SUB=afrimgsm/; fi
  for FMT in nochat chat; do
    for R in kinyacolbert kinyacolbert-wkin; do
      echo; echo "################ \$M \$BENCH \$FMT \$R ################"
      if RETRIEVER=\$R RAG_K=1 RAG_BENCH=\$BENCH bash slurm/run.sbatch scripts/run_eval.sh \$M \$FMT; then
        SUMMARY+=("\$BENCH \$FMT \$R: run OK")
      else
        SUMMARY+=("\$BENCH \$FMT \$R: RUN FAILED"); continue
      fi
      BASE=results/raw/baseline/\$M/\$FMT
      if find "\$BASE" -name "samples_\${BASETASK}_prompt_1_*.jsonl*" 2>/dev/null | grep -q .; then
        echo "===== \$M \$BENCH \$FMT: \$R k=1 vs no retrieval ====="
        python analysis/compare_runs.py --base "\$BASE" --base-task \$BASETASK \
          --rag results/raw/rag/\$R-k1/\$SUB\$M/\$FMT --rag-task \${BENCH}_rag_kin || echo "(comparison failed)"
      else echo "(no no-retrieval run with sample logs for \$M \$BENCH \$FMT)"; fi
    done
  done
done
echo; echo "================ SUMMARY (\$M) ================"
printf '%s\n' "\${SUMMARY[@]}"
EOF
chmod +x logs/gemma4-rag.sh
DEP=""; [ -n "${AFTER:-}" ] && DEP="--dependency=afterok:$AFTER"
J=$(sbatch --parsable $DEP --job-name=gemma4-rag --partition=h100week --time=3-00:00:00 \
  --gres=gpu:1 --cpus-per-task=8 --mem=96G --output=logs/gemma4-rag-%j.out logs/gemma4-rag.sh)
echo "submitted $J (Gemma 4: AfriMMLU + AfriMGSM x original + W-Kin KinyaColBERT x nochat/chat)"
squeue -u "$USER"
echo "Progress: grep '################\|FAILED' logs/gemma4-rag-$J.out"
echo "Results:  grep -E '^####|^prompt|^ +[1-5] |^across|SUMMARY|run OK|FAILED' logs/gemma4-rag-$J.out"