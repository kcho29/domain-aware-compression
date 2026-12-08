#!/bin/bash
# Export & benchmark REAL packed 4-bit AWQ/MoeWNA16 Qwen3-30B-A3B checkpoints
# in vLLM 0.32 (--quantization moe_wna16), measuring real on-disk GB, real GPU
# VRAM usage, real throughput, and exact AIME24 accuracy parity vs fake-quant.
#
# Usage: FAST=0 FORCE=condo slurm/submit.sh slurm/verify_packed_int4.sbatch
#SBATCH --job-name=q30b-pack4
#SBATCH --time=05:00:00
#SBATCH --mem=160G
#SBATCH --cpus-per-task=8
#SBATCH --output=/oscar/scratch/%u/easyep/logs/%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$HOME/easyep}/slurm/common.sh"

SHM=/dev/shm/easyep-${SLURM_JOB_ID}
trap 'rm -rf "$SHM"' EXIT
mkdir -p "$SHM"

KEEP="$WORK/keep/math_easyep_k64.json"
CALIB="$WORK/calib/math/aime23.jsonl"
TCACHE="$WORK/teacher_cache/math"

# 1) Prune + 4-bit RTN -> real packed INT4 (direct parity check vs runs/eval/math_easyep_k64_q4)
#    Run per-benchmark so each summary saves as soon as it finishes (Triton WNA16 is ~300 tok/s).
TAG1="math_easyep_k64_q4_packed"
OUT1="$WORK/eval/$TAG1"
if [ ! -f "$OUT1/aime24.summary.json" ] || [ ! -f "$OUT1/aime25.summary.json" ]; then
  echo "==== [pack4] Building $TAG1 ($(date)) ===="
  $HF_PY -m easyep.quant --model "$MODEL" --keep "$KEEP" --bits 4 --group 128 --out "$SHM/k64_q4_fake"
  $HF_PY -m easyep.pack_gptq --in "$SHM/k64_q4_fake" --out "$SHM/k64_q4_packed" --group-size 128
  mkdir -p "$OUT1"
  cp "$SHM/k64_q4_fake/easyep_quant.json" "$SHM/k64_q4_packed/easyep_pack.json" "$OUT1/"
  rm -rf "$SHM/k64_q4_fake"
  for B in aime24 aime25; do
    [ -f "$OUT1/${B}.summary.json" ] && continue
    EASYEP_QUANT=moe_wna16 $VLLM_PY -m easyep.generate \
      --model "$SHM/k64_q4_packed" --benches "$B" --out "$OUT1" --tag "$TAG1"
  done
  rm -rf "$SHM/k64_q4_packed"
fi

# 2) Prune + 4-bit Domain GPTQ + Router Heal -> real packed INT4 (full 3-stage pipeline!)
TAG2="math_easyep_k64_g4-math-160k_heal-router-200_packed"
OUT2="$WORK/eval/$TAG2"
if [ ! -f "$OUT2/aime24.summary.json" ] || [ ! -f "$OUT2/aime25.summary.json" ]; then
  echo "==== [pack4] Building $TAG2 ($(date)) ===="
  $HF_PY -m easyep.gptq --model "$MODEL" --calib "$CALIB" --keep "$KEEP" \
    --bits 4 --group 128 --max-tokens 160000 --out "$SHM/k64_g4_fake"
  $HF_PY -m easyep.heal --student "$SHM/k64_g4_fake" --teacher "$MODEL" --calib "$CALIB" \
    --teacher-cache "$TCACHE" --loss kl --train router --steps 200 --lr 1e-4 --out "$SHM/k64_g4_healed_fake"
  rm -rf "$SHM/k64_g4_fake"
  $HF_PY -m easyep.pack_gptq --in "$SHM/k64_g4_healed_fake" --out "$SHM/k64_g4_packed" --group-size 128
  mkdir -p "$OUT2"
  cp "$SHM/k64_g4_healed_fake/easyep_quant.json" "$SHM/k64_g4_healed_fake/easyep_heal.json" \
     "$SHM/k64_g4_packed/easyep_pack.json" "$OUT2/" 2>/dev/null || true
  rm -rf "$SHM/k64_g4_healed_fake"
  for B in aime24 aime25; do
    [ -f "$OUT2/${B}.summary.json" ] && continue
    EASYEP_QUANT=moe_wna16 $VLLM_PY -m easyep.generate \
      --model "$SHM/k64_g4_packed" --benches "$B" --out "$OUT2" --tag "$TAG2"
  done
  rm -rf "$SHM/k64_g4_packed"
fi

echo "==== [pack4] DONE ($(date)) ===="
