#!/bin/bash
# Retrieval-augmented AfriMGSM (Kinyarwanda, k=1) with both KinyaColBERT checkpoints, all models, chat and nochat.
# Two Slurm jobs; the second starts only if the first succeeded. Nothing heavy runs on the access node.
#   job 1  prepare  [CPU]  export the 250 AfriMGSM test questions (export_afrimgsm_queries.py) and parse them with
#                          MorphoKIN (parse_morphokin.sh) -> KCB_WORK_DIR/parsed_afrimgsm_query_text.txt
#   job 2  run      [GPU]  a. retrieval with the original (agriculture) and the W-Kin fine-tuned checkpoint
#                             -> results/retrieval/{kinyacolbert,kinyacolbert-wkin}/afrimgsm_kin.jsonl
#                          b. smoke test (Gemma 2, 5 questions); stops everything if it fails
#                          c. every model x format x retriever via run_eval.sh (RAG_BENCH=afrimgsm, RAG_K=1)
#                             -> results/raw/rag/<retriever>-k1/afrimgsm/<model>/<format>/
#                          d. compare_runs.py vs each model's no-retrieval AfriMGSM run
#   bash scripts/kinyacolbert/submit_afrimgsm_rag.sh
#   RUNS="gemma2-27b:nochat" RETRIEVERS="kinyacolbert-wkin" bash scripts/kinyacolbert/submit_afrimgsm_rag.sh   # subset
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
set -a; source configs/paths.env; [ -f configs/paths.local.env ] && source configs/paths.local.env; set +a
WKIN_CKPT=/local/scratch/pcyebuk/data/kinyacolbert/wkin_titles/run/kinya_colbert_large_wkin_titles.pt
RUNS=${RUNS:-"gemma2-27b:nochat gemma2-27b:chat qwen38-27b:nochat qwen38-27b:chat gptoss-20b:nochat gptoss-20b:chat gptoss-120b:nochat gptoss-120b:chat"}
RETRIEVERS=${RETRIEVERS:-"kinyacolbert-wkin kinyacolbert"}
ENV="source /local/scratch/pcyebuk/miniconda/etc/profile.d/conda.sh && conda activate kin-eval"
for f in tasks/afrimgsm_rag/utils.py scripts/kinyacolbert/export_afrimgsm_queries.py; do
  [ -f "$f" ] || { echo "missing $f (copy the new files first)"; exit 1; }
done
grep -q "RAG_BENCH" scripts/run_eval.sh || { echo "scripts/run_eval.sh has no RAG_BENCH: copy the updated run_eval.sh"; exit 1; }
grep -q -- "--queries" scripts/kinyacolbert/retrieve_kinyacolbert.py || { echo "copy the updated retrieve_kinyacolbert.py"; exit 1; }
[ -s "$WKIN_CKPT" ] || { echo "missing W-Kin checkpoint $WKIN_CKPT"; exit 1; }
mkdir -p logs results/analysis

# ---- job 1: export + parse (CPU) ----
if [ -s "$KCB_WORK_DIR/parsed_afrimgsm_query_text.txt" ]; then
  echo "AfriMGSM questions already parsed: skipping job 1"; DEP=""
else
  # a bash script, not --wrap: --wrap runs under sh, which has no `source`
  cat > logs/mgsm-prep.sh <<EOF
#!/bin/bash
set -euo pipefail
cd $REPO
$ENV
set -a; source configs/paths.env; [ -f configs/paths.local.env ] && source configs/paths.local.env; set +a
python scripts/kinyacolbert/export_afrimgsm_queries.py
bash scripts/kinyacolbert/parse_morphokin.sh $KCB_WORK_DIR afrimgsm_query_text.txt 8
EOF
  chmod +x logs/mgsm-prep.sh
  J1=$(sbatch --parsable --job-name=mgsm-prep --partition=h100hour --time=00:45:00 --cpus-per-task=8 --mem=64G \
       --output=logs/mgsm-prep-%j.out logs/mgsm-prep.sh)
  echo "job 1 prepare   $J1"; DEP="--dependency=afterok:$J1"
fi

# ---- job 2: retrieval + runs (GPU) ----
cat > logs/mgsm-rag.sh <<EOF
#!/bin/bash
set -uo pipefail
cd $REPO
$ENV
export PYTHONPATH=$DEEPKIN_AGAI\${PYTHONPATH:+:\$PYTHONPATH}
ckpt() { if [ "\$1" = kinyacolbert-wkin ]; then echo $WKIN_CKPT; else echo $KINYACOLBERT_CKPT; fi; }
for R in $RETRIEVERS; do
  F=results/retrieval/\$R/afrimgsm_kin.jsonl
  if [ -s "\$F" ]; then echo "== retrieval \$R: exists (\$F)"; continue; fi
  echo "== retrieval \$R"
  python scripts/kinyacolbert/retrieve_kinyacolbert.py "\$F" --queries afrimgsm --splits test --ckpt "\$(ckpt \$R)" --force \
    || { echo "RETRIEVAL FAILED for \$R"; exit 1; }
done
echo "== smoke test: Gemma 2, 5 questions"
FIRST=\$(echo $RETRIEVERS | cut -d' ' -f1)
RETRIEVER=\$FIRST RAG_K=1 RAG_BENCH=afrimgsm bash slurm/run.sbatch scripts/run_eval.sh gemma2-27b nochat 5 \
  || { echo "SMOKE TEST FAILED: fix before the full runs"; exit 1; }
SUMMARY=()
for RUNSPEC in $RUNS; do
  M=\${RUNSPEC%%:*}; FMT=\${RUNSPEC##*:}
  for R in $RETRIEVERS; do
    echo; echo "################ \$M \$FMT \$R ################"
    if RETRIEVER=\$R RAG_K=1 RAG_BENCH=afrimgsm bash slurm/run.sbatch scripts/run_eval.sh \$M \$FMT; then
      SUMMARY+=("\$M \$FMT \$R: run OK")
    else
      SUMMARY+=("\$M \$FMT \$R: RUN FAILED"); continue
    fi
    BASE=""
    for d in results/raw/baseline/\$M/\$FMT results/raw/baseline/rerun-*/\$M/\$FMT; do
      [ -d "\$d" ] && find "\$d" -name "samples_afrimgsm_kin_prompt_1_*.jsonl*" | grep -q . && { BASE=\$d; break; }
    done
    if [ -n "\$BASE" ]; then
      echo "===== \$M \$FMT: \$R k=1 vs no retrieval (\$BASE) ====="
      python analysis/compare_runs.py --base "\$BASE" --base-task afrimgsm_kin \
        --rag results/raw/rag/\$R-k1/afrimgsm/\$M/\$FMT --rag-task afrimgsm_rag_kin || echo "(comparison failed)"
    else echo "(no AfriMGSM no-retrieval run with sample logs for \$M \$FMT)"; fi
  done
done
echo; echo "================ SUMMARY ================"
printf '%s\n' "\${SUMMARY[@]}"
EOF
chmod +x logs/mgsm-rag.sh
J2=$(sbatch --parsable $DEP --job-name=mgsm-rag --partition=h100week --time=4-00:00:00 \
  --gres=gpu:1 --cpus-per-task=8 --mem=96G --output=logs/mgsm-rag-%j.out logs/mgsm-rag.sh)
echo "job 2 run       $J2   (runs: $RUNS; retrievers: $RETRIEVERS)"
squeue -u "$USER"
echo "Progress: grep '################\|FAILED\|smoke' logs/mgsm-rag-$J2.out"
echo "Results:  grep -E '^####|^prompt|^ +[1-5] |^across|SUMMARY|run OK|FAILED' logs/mgsm-rag-$J2.out"