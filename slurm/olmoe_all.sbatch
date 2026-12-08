#!/bin/bash
# allenai/OLMoE-1B-7B-0125-Instruct (6.9B total / 1.3B active, 13.84 GB bf16, 16L x 64E top-8)
# All-in-one 1-GPU edge-compression study: 13.84 GB -> 2.22 GB (k32+3b) / 1.90 GB (k24+3b) / 1.59 GB (k16+3b) / 1.84 GB (k32+2b).
# Idempotent: skips any finished summary/file on resume.
#
# usage:
#   FORCE=condo slurm/submit.sh -J olmoe-all --gres=gpu:1 --mem=96G -t 06:00:00 \
#     -o /oscar/scratch/$USER/easyep_olmoe/logs/%x-%j.out slurm/olmoe_all.sbatch
#SBATCH -J olmoe-all
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /oscar/scratch/%u/easyep_olmoe/logs/%x-%j.out
set -euo pipefail
export MODEL="allenai/OLMoE-1B-7B-0125-Instruct"
export WORK="/oscar/scratch/$USER/easyep_olmoe"
export NGPU=1
source "$HOME/easyep/slurm/common.sh"

mkdir -p "$WORK"/{calib,scores,keep,div,eval,teacher,logs}
CKPT_ROOT="/dev/shm/easyep_olmoe-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

MAXLEN=4096
gen() { "$VLLM_PY" -m easyep.generate --model "$MODEL" --tp 1 --max-model-len "$MAXLEN" "$@"; }

# =============================================================================
# STAGE 1: Disjoint calibration (gsm8k_train, medqa_train) + Full baselines
# =============================================================================
echo "================ STAGE 1: CALIB + FULL BASELINES ($(date)) ================"
[ -f "$WORK/calib/math/gsm8k_train.summary.json" ] || \
  gen --benches gsm8k_train --limit 300 --n 1 --save-tokens --tag calib_math --out-dir "$WORK/calib/math"
[ -f "$WORK/calib/medical/medqa_train.summary.json" ] || \
  gen --benches medqa_train --limit 200 --n 1 --save-tokens --tag calib_medical --out-dir "$WORK/calib/medical"

[ -f "$WORK/eval/full/medqa_test.summary.json" ] || \
  gen --benches gsm8k math500 medqa_test --n 1 --save-tokens --tag full --out-dir "$WORK/eval/full"

# =============================================================================
# STAGE 2: Score + Select + Divergence screen (64 -> 48/40/32/24/16 experts)
# =============================================================================
echo "================ STAGE 2: SCORE + SELECT + DIVERGENCE ($(date)) ================"
[ -f "$WORK/scores/math.npz" ] || \
  "$HF_PY" -m easyep.score --model "$MODEL" --calib "$WORK/calib/math/gsm8k_train.jsonl" --out "$WORK/scores/math.npz"
[ -f "$WORK/scores/medical.npz" ] || \
  "$HF_PY" -m easyep.score --model "$MODEL" --calib "$WORK/calib/medical/medqa_train.jsonl" --out "$WORK/scores/medical.npz"

for DOM in math medical; do
  for M in easyep gating frequency random; do
    for K in 48 40 32 24 16; do
      [ -f "$WORK/keep/${DOM}_${M}_k${K}.json" ] || \
        "$HF_PY" -m easyep.select --scores "$WORK/scores/$DOM.npz" --method "$M" --keep "$K" \
          --out "$WORK/keep/${DOM}_${M}_k${K}.json"
    done
  done
done

if [ ! -f "$WORK/div/gsm8k.summary.json" ]; then
  "$HF_PY" -m easyep.divergence --model "$MODEL" --bench gsm8k --full-dir "$WORK/eval/full" \
    --keep-dir "$WORK/keep" --n-seq 30 --max-len "$MAXLEN" --topk-configs \
    --configs math_easyep_k48 math_easyep_k40 math_easyep_k32 math_easyep_k24 math_easyep_k16 \
              math_gating_k48 math_gating_k40 math_gating_k32 math_gating_k24 math_gating_k16 \
              math_frequency_k32 math_frequency_k24 math_random_k32 \
    --quant full:q3 math_easyep_k32:q3 math_easyep_k24:q3 math_easyep_k16:q3 math_easyep_k32:q2 \
    --out "$WORK/div/gsm8k.npz"
fi

# =============================================================================
# STAGE 3: Compression frontier (13.84 GB -> 2.22 GB / 1.90 GB / 1.59 GB)
# =============================================================================
run_cfg() {
  # run_cfg <dom> <method|full> <keep|full> <quant: none|q3|g3|g2> <heal: none|kl|ce> <benches...>
  local DOM=$1 METHOD=$2 KEEP=$3 QUANT=$4 HEAL=$5; shift 5
  local TAG
  if [ "$METHOD" = full ]; then
    TAG="full"
  else
    TAG="${DOM}_${METHOD}_k${KEEP}"
  fi
  [ "$QUANT" = q3 ] && TAG="${TAG}_q3"
  [ "$QUANT" = g3 ] && TAG="${TAG}_g3-${DOM}-160k"
  [ "$QUANT" = g2 ] && TAG="${TAG}_g2-${DOM}-160k"
  [ "$HEAL" = kl ] && TAG="${TAG}_heal-router-200"
  [ "$HEAL" = ce ] && TAG="${TAG}_heal-ce-router-200"

  local MISSING=0
  for b in "$@"; do
    [ -f "$WORK/eval/$TAG/$b.summary.json" ] || MISSING=1
  done
  if [ "$MISSING" = 0 ]; then
    echo "[olmoe] $TAG: all summaries exist, skipping"
    return 0
  fi

  echo "---- [olmoe] Building & evaluating $TAG on ($*) ($(date)) ----"
  local CKPT="$CKPT_ROOT/$TAG"
  local CALIB
  if [ "$DOM" = math ]; then CALIB="$WORK/calib/math/gsm8k_train.jsonl"; else CALIB="$WORK/calib/medical/medqa_train.jsonl"; fi
  local KEEP_FLAG=()
  [ "$METHOD" != full ] && KEEP_FLAG=(--keep "$WORK/keep/${DOM}_${METHOD}_k${KEEP}.json")

  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  if [ "$QUANT" = g3 ] || [ "$QUANT" = g2 ]; then
    local BITS="${QUANT#g}"
    "$HF_PY" -m easyep.gptq --model "$MODEL" "${KEEP_FLAG[@]}" \
      --calib "$CALIB" --bits "$BITS" --max-tokens 160000 --max-len "$MAXLEN" --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  elif [ "$QUANT" = q3 ]; then
    "$HF_PY" -m easyep.quant --model "$MODEL" "${KEEP_FLAG[@]}" --bits 3 --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  else
    "$HF_PY" -m easyep.prune --model "$MODEL" "${KEEP_FLAG[@]}" --out "$CKPT"
  fi

  if [ "$HEAL" = kl ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router --steps 200 --max-len "$MAXLEN" \
      --teacher-cache "$WORK/teacher/${DOM}__$(basename "$MODEL").pt" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  elif [ "$HEAL" = ce ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --calib "$CALIB" --loss ce \
      --train router --steps 200 --max-len "$MAXLEN" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  fi

  "$VLLM_PY" -m easyep.generate --model "$CKPT" --benches "$@" --n 1 --tp 1 --max-model-len "$MAXLEN" \
    --tag "$TAG" --out-dir "$WORK/eval/$TAG"
  rm -rf "$CKPT"
  echo "---- [olmoe] Finished $TAG ($(date)) ----"
}

echo "================ STAGE 3A: MATH FRONTIER (GSM8K + MATH-500) ($(date)) ================"
MB=(gsm8k math500)
# 1. Pure pruning ladder (10.6 / 7.4 / 5.8 / 4.2 GB)
for K in 48 32 24 16; do
  run_cfg math easyep "$K" none none "${MB[@]}"
done

# 2. H-sel at k=32 (50% cut, 7.4 GB) + k=24 (62.5% cut, 5.8 GB)
run_cfg math easyep    32 none kl   "${MB[@]}"
run_cfg math gating    32 none none "${MB[@]}"
run_cfg math gating    32 none kl   "${MB[@]}"
run_cfg math gating    32 none ce   "${MB[@]}"
run_cfg math frequency 32 none none "${MB[@]}"
run_cfg math frequency 32 none kl   "${MB[@]}"
run_cfg math random    32 none kl   "${MB[@]}"

run_cfg math easyep    24 none kl   "${MB[@]}"
run_cfg math gating    24 none none "${MB[@]}"
run_cfg math gating    24 none kl   "${MB[@]}"
run_cfg math frequency 24 none kl   "${MB[@]}"

# 3. Full 3-bit baselines (3.49 GB)
run_cfg math full full q3 none "${MB[@]}"
run_cfg math full full g3 none "${MB[@]}"

# 4. 2x2 synergy at k=32 (2.22 GB, 6.2x smaller)
run_cfg math easyep 32 q3 none "${MB[@]}"
run_cfg math easyep 32 g3 none "${MB[@]}"
run_cfg math easyep 32 q3 kl   "${MB[@]}"
run_cfg math easyep 32 g3 kl   "${MB[@]}"

# 5. 2x2 synergy at k=24 (1.90 GB, 7.3x smaller -- SUB-2 GB!)
run_cfg math easyep 24 q3 none "${MB[@]}"
run_cfg math easyep 24 g3 none "${MB[@]}"
run_cfg math easyep 24 q3 kl   "${MB[@]}"
run_cfg math easyep 24 g3 kl   "${MB[@]}"

# 6. Extreme cliff probes: k=16 (4.2 GB bf16 & 1.59 GB 3-bit) and k=32 2-bit (1.84 GB)
run_cfg math easyep 16 none kl "${MB[@]}"
run_cfg math easyep 16 g3   kl "${MB[@]}"
run_cfg math easyep 32 g2   kl "${MB[@]}"

echo "================ STAGE 3B: MEDICAL REPLICATION (MedQA) ($(date)) ================"
run_cfg medical easyep 32 none none medqa_test
run_cfg medical easyep 32 none kl   medqa_test
run_cfg medical gating 32 none none medqa_test
run_cfg medical gating 32 none kl   medqa_test
run_cfg medical easyep 32 q3   none medqa_test
run_cfg medical easyep 32 g3   kl   medqa_test
run_cfg medical easyep 24 g3   kl   medqa_test

echo "================ ALL OLMoE STAGES COMPLETE ($(date)) ================"
