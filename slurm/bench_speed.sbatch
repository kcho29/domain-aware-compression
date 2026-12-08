#!/bin/bash
# Controlled same-GPU vLLM throughput benchmark: full vs pruned checkpoints (k64, k48).
# usage: slurm/submit.sh slurm/bench_speed.sbatch [domain=math]
#SBATCH -J easyep-speed
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 1:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"
DOM=${1:-math}
OUT="$WORK/speed"
mkdir -p "$OUT"
CKPT_ROOT=${CKPT_ROOT:-/dev/shm/easyep-speed-${SLURM_JOB_ID:-$$}}
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

"$VLLM_PY" -m easyep.bench_speed --model "$MODEL" --tag full --tp "$NGPU" --out "$OUT/full.json"

for K in 64 48; do
  TAG="${DOM}_easyep_k${K}"
  [ -f "$WORK/keep/$TAG.json" ] || \
    "$HF_PY" -m easyep.select --scores "$WORK/scores/$DOM.npz" --method easyep --keep "$K" --out "$WORK/keep/$TAG.json"
  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$WORK/keep/$TAG.json" --out "$CKPT_ROOT/$TAG"
  "$VLLM_PY" -m easyep.bench_speed --model "$CKPT_ROOT/$TAG" --tag "$TAG" --tp "$NGPU" --out "$OUT/$TAG.json"
  rm -rf "$CKPT_ROOT/$TAG"
done
