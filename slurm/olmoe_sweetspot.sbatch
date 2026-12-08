#!/bin/bash
# OLMoE-1B-7B-0125-Instruct full 2D (experts k x bit-width 2..8) frontier sweep (~1.5-2h on 1 GPU).
# Maps matched-memory trade-offs across ~2.5-2.9 GB, ~3.5 GB, and ~4.3 GB:
#   - ~2.6 GB: full+2b (2.68) vs k40+3b (2.54) vs k32+4b (2.63) vs k48+3b (2.86)
#   - ~3.5 GB: full+3b (3.49) vs k48+4b (3.46) vs k32+6b (3.44)
#   - ~4.3 GB: full+4b (4.30) vs k40+6b (4.06) vs k32+8b (4.25)
#SBATCH -J olmoe-bits
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o /oscar/scratch/%u/easyep_olmoe/logs/%x-%j.out
set -euo pipefail
export MODEL="allenai/OLMoE-1B-7B-0125-Instruct"
export WORK="/oscar/scratch/$USER/easyep_olmoe"
export NGPU=1
source "$HOME/easyep/slurm/common.sh"

mkdir -p "$WORK"/{div,eval,teacher,logs}
CKPT_ROOT="/dev/shm/easyep_olmoe_bits-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

MAXLEN=4096
CALIB="$WORK/calib/math/gsm8k_train.jsonl"
MB=(gsm8k math500)

# 0. Fast 30-second 2D divergence screen over k in {64,48,40,32,24} x bits in {2,3,4,5,6,8}
if [ ! -f "$WORK/div/gsm8k_bits2d.summary.json" ]; then
  QSPECS=()
  for STEM in full math_easyep_k48 math_easyep_k40 math_easyep_k32 math_easyep_k24; do
    for B in 2 3 4 5 6 8; do
      QSPECS+=("${STEM}:q${B}")
    done
  done
  "$HF_PY" -m easyep.divergence --model "$MODEL" --bench gsm8k --full-dir "$WORK/eval/full" \
    --keep-dir "$WORK/keep" --n-seq 30 --max-len "$MAXLEN" --topk-configs \
    --configs math_easyep_k48 math_easyep_k40 math_easyep_k32 math_easyep_k24 \
    --quant "${QSPECS[@]}" --out "$WORK/div/gsm8k_bits2d.npz"
fi

run_cfg() {
  # run_cfg <method|full> <keep|full> <quant: none|qB|gB> <heal: none|kl>
  local METHOD=$1 KEEP=$2 QUANT=$3 HEAL=$4
  local TAG
  if [ "$METHOD" = full ]; then TAG="full"; else TAG="math_${METHOD}_k${KEEP}"; fi
  if [[ "$QUANT" == q* ]]; then
    TAG="${TAG}_${QUANT}"
  elif [[ "$QUANT" == g* ]]; then
    TAG="${TAG}_${QUANT}-math-160k"
  fi
  [ "$HEAL" = kl ] && TAG="${TAG}_heal-router-200"

  local MISSING=0
  for b in "${MB[@]}"; do [ -f "$WORK/eval/$TAG/$b.summary.json" ] || MISSING=1; done
  if [ "$MISSING" = 0 ]; then echo "[olmoe-bits] $TAG: exists, skipping"; return 0; fi

  echo "---- [olmoe-bits] $TAG ($(date)) ----"
  local CKPT="$CKPT_ROOT/$TAG"
  local KEEP_FLAG=()
  [ "$METHOD" != full ] && KEEP_FLAG=(--keep "$WORK/keep/math_${METHOD}_k${KEEP}.json")
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  if [[ "$QUANT" == g* ]]; then
    local BITS="${QUANT#g}"
    "$HF_PY" -m easyep.gptq --model "$MODEL" "${KEEP_FLAG[@]}" \
      --calib "$CALIB" --bits "$BITS" --max-tokens 160000 --max-len "$MAXLEN" --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  elif [[ "$QUANT" == q* ]]; then
    local BITS="${QUANT#q}"
    "$HF_PY" -m easyep.quant --model "$MODEL" "${KEEP_FLAG[@]}" --bits "$BITS" --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  else
    "$HF_PY" -m easyep.prune --model "$MODEL" "${KEEP_FLAG[@]}" --out "$CKPT"
  fi

  if [ "$HEAL" = kl ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router --steps 200 --max-len "$MAXLEN" \
      --teacher-cache "$WORK/teacher/math__$(basename "$MODEL").pt" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  fi

  "$VLLM_PY" -m easyep.generate --model "$CKPT" --benches "${MB[@]}" --n 1 --tp 1 --max-model-len "$MAXLEN" \
    --tag "$TAG" --out-dir "$WORK/eval/$TAG"
  rm -rf "$CKPT"
  echo "---- [olmoe-bits] Finished $TAG ($(date)) ----"
}

# 1. Full (64 experts): 2, 3, 4, 6, 8-bit
run_cfg full   full g2 kl
run_cfg full   full g3 kl
run_cfg full   full q4 none
run_cfg full   full g4 kl
run_cfg full   full q6 none
run_cfg full   full q8 none

# 2. k=48 (25% cut): bf16+heal, 3, 4, 6, 8-bit
run_cfg easyep 48   none kl
run_cfg easyep 48   q3   none
run_cfg easyep 48   g3   none
run_cfg easyep 48   g3   kl
run_cfg easyep 48   q4   none
run_cfg easyep 48   g4   kl
run_cfg easyep 48   g6   kl
run_cfg easyep 48   q8   kl

# 3. k=40 (37.5% cut): bf16 / bf16+heal, 3, 4, 6-bit
run_cfg easyep 40   none none
run_cfg easyep 40   none kl
run_cfg easyep 40   q3   none
run_cfg easyep 40   g3   none
run_cfg easyep 40   g3   kl
run_cfg easyep 40   q4   none
run_cfg easyep 40   g4   kl
run_cfg easyep 40   g6   kl

# 4. k=32 (50% cut): 4, 6, 8-bit (matched-memory comparisons vs k40/k48/full)
run_cfg easyep 32   q4   none
run_cfg easyep 32   g4   kl
run_cfg easyep 32   g6   kl
run_cfg easyep 32   q8   kl

echo "================ OLMoE 2D BIT-WIDTH SWEEP COMPLETE ($(date)) ================"
