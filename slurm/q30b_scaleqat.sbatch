#!/bin/bash
# Qwen3-30B-A3B Scale-QAT frontier push:
#   1) math_easyep_k64_g2 (2-bit Domain GPTQ, ~6.7 GB = 9.1x smaller than 61.1 GB!) + Scale-QAT (0 extra bytes!)
#   2) math_easyep_k48_g3 (3-bit Domain GPTQ, 7.4 GB = 8.3x smaller) + Scale-QAT (beating 61.4% router-only?)
#   3) math_easyep_k64_g3 (3-bit Domain GPTQ, 8.8 GB = 7.0x smaller) + Scale-QAT (beating 64.6% router-only?)
#SBATCH -J q30b-scaleqat
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 10:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"

CKPT_ROOT="/dev/shm/easyep-sqat-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

CALIB="$WORK/calib/math/aime23.jsonl"
TCACHE="$WORK/teacher/math__Qwen3-30B-A3B.pt"

_IDX=0
run_sqat() {
  _IDX=$((_IDX + 1))
  [ -n "${SHARD_N:-}" ] && [ $(( (_IDX - 1) % SHARD_N )) -ne "${SHARD_I:-0}" ] && return 0
  local KEEP=$1 BITS=$2 TGROUPS=$3 STEPS=$4 LR=$5
  local TAG="math_easyep_k${KEEP}_g${BITS}-math-160k_heal-${TGROUPS//,/+}-${STEPS}"
  if [ -f "$WORK/eval/$TAG/aime24.summary.json" ] && [ -f "$WORK/eval/$TAG/aime25.summary.json" ] && [ -f "$WORK/eval/$TAG/hmmt25.summary.json" ]; then
    echo "[q30b-sqat] $TAG done, skipping"; return 0
  fi
  echo "==== [q30b-sqat] Building $TAG ($(date)) ===="
  local CKPT="$CKPT_ROOT/$TAG"
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  "$HF_PY" -m easyep.gptq --model "$MODEL" --keep "$WORK/keep/math_easyep_k${KEEP}.json" \
    --calib "$CALIB" --bits "$BITS" --max-tokens 160000 --out "$CKPT"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"

  "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
    --train "$TGROUPS" --steps "$STEPS" --lr "$LR" --teacher-cache "$TCACHE" --out "$CKPT.healed"
  rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
  cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"

  "$VLLM_PY" -m easyep.generate --model "$CKPT" --benches aime24 aime25 hmmt25 --n 4 --tp "$NGPU" \
    --tag "$TAG" --out-dir "$WORK/eval/$TAG"
  rm -rf "$CKPT"
  echo "==== [q30b-sqat] Finished $TAG ($(date)) ===="
}

# 7.4 GB (k48, 3-bit), 8.8 GB (k64, 3-bit), and ultra-compressed 6.7 GB (k64, 2-bit = 9.1x smaller!)
run_sqat 48 3 "router,attn,scales,norms" 250 1e-4
run_sqat 64 2 "router,attn,scales,norms" 300 1.5e-4
run_sqat 64 3 "router,attn,scales,norms" 250 1e-4

echo "================ Qwen3-30B SCALE-QAT COMPLETE ($(date)) ================"
