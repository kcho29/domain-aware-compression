#!/bin/bash
# Qwen3-235B-A22B stage 1: calibration generations (math, medical) + full-model baselines, one 8-GPU job.
# usage: source slurm/q235.env && FORCE=scavenger slurm/submit.sh --gres=gpu:8 --mem=300G slurm/q235_full.sbatch
# Math evals use N=4 samples/problem (the 30B healsel arm used N=4 too); MedQA keeps its default n=1.
#SBATCH -J q235-full
#SBATCH -c 8
#SBATCH --mem=300G
#SBATCH -t 12:00:00
#SBATCH -o /oscar/scratch/%u/easyep235/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"
[ "$MODEL" = Qwen/Qwen3-235B-A22B ] || { echo "source slurm/q235.env first"; exit 1; }
gen() { "$VLLM_PY" -m easyep.generate --model "$MODEL" --tp "$NGPU" "$@"; }
for DOM in math medical; do       # idempotent (scavenger requeue): skip finished pieces
  B=$(calib_bench "$DOM")
  [ -f "$WORK/calib/$DOM/$B.summary.json" ] || \
    gen --benches "$B" --limit 25 --n 1 --save-tokens --tag "calib_$DOM" --out-dir "$WORK/calib/$DOM"
done
[ -f "$WORK/eval/full/hmmt25.summary.json" ] || gen --benches aime24 aime25 hmmt25 --n 4 --tag full --out-dir "$WORK/eval/full"
[ -f "$WORK/eval/full/medqa_test.summary.json" ] || gen --benches medqa_test --tag full --out-dir "$WORK/eval/full"
