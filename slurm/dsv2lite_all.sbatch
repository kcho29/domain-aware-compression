#!/bin/bash
# Cross-lab small MoE #2: deepseek-ai/DeepSeek-V2-Lite-Chat (DeepSeek, 15.7B total / 2.4B active)
# Architecture: DeepseekV2ForCausalLM — 27 layers (L0 dense, L1-26 MoE), 64 routed + 2 SHARED experts,
# top-6, softmax routing + MLA attention!
# Evaluates Math (GSM8K + MATH-500) AND Coding (HumanEval + MBPP).
# Designed for 1x H100/Max-Q (no B200 needed): GPUS="h100|maxq" FORCE=condo slurm/submit.sh slurm/dsv2lite_all.sbatch
#SBATCH -J dsv2lite-all
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 10:00:00
#SBATCH -o /oscar/scratch/%u/easyep_dsv2lite/logs/%x-%j.out
set -euo pipefail
export MODEL="deepseek-ai/DeepSeek-V2-Lite-Chat"
export WORK="/oscar/scratch/${USER}/easyep_dsv2lite"
export EASYEP_ATTN="${EASYEP_ATTN:-TRITON_MLA}"
source "$HOME/easyep/slurm/common.sh"

mkdir -p "$WORK"/{calib,scores,keep,eval,teacher,logs}
CKPT_ROOT="/dev/shm/easyep-dsv2lite-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

MAXLEN=4096
gen() { "$VLLM_PY" -m easyep.generate --model "$MODEL" --tp "$NGPU" --max-model-len "$MAXLEN" "$@"; }

if [ -z "${SKIP_PREP:-}" ]; then
echo "================ STAGE 1: CALIB + FULL BASELINES ($(date)) ================"
[ -f "$WORK/calib/math/gsm8k_train.summary.json" ] || \
  gen --benches gsm8k_train --limit 200 --n 1 --save-tokens --tag calib_math --out-dir "$WORK/calib/math"
[ -f "$WORK/calib/code/mbpp_train.summary.json" ] || \
  gen --benches mbpp_train --limit 120 --n 1 --save-tokens --tag calib_code --out-dir "$WORK/calib/code"
[ -f "$WORK/eval/full/mbpp.summary.json" ] || \
  gen --benches gsm8k math500 humaneval mbpp --tag full --out-dir "$WORK/eval/full"

echo "================ STAGE 2: SCORE + SELECT ($(date)) ================"
for DOM in math code; do
  B=$([ "$DOM" = math ] && echo gsm8k_train || echo mbpp_train)
  [ -f "$WORK/scores/$DOM.npz" ] || \
    "$HF_PY" -m easyep.score --model "$MODEL" --calib "$WORK/calib/$DOM/$B.jsonl" --out "$WORK/scores/$DOM.npz"
  for M in easyep gating frequency random; do
    for K in 48 32; do
      [ -f "$WORK/keep/${DOM}_${M}_k${K}.json" ] || \
        "$HF_PY" -m easyep.select --scores "$WORK/scores/$DOM.npz" --method "$M" --keep "$K" \
          --out "$WORK/keep/${DOM}_${M}_k${K}.json"
    done
  done
done
fi
[ -n "${ONLY_PREP:-}" ] && { echo "[dsv2lite] ONLY_PREP done"; exit 0; }

_IDX=0
run_cfg() {
  _IDX=$((_IDX + 1))
  [ -n "${SHARD_N:-}" ] && [ $(( (_IDX - 1) % SHARD_N )) -ne "${SHARD_I:-0}" ] && return 0
  local DOM=$1 METHOD=$2 KEEP=$3 QUANT=$4 HEAL=$5; shift 5
  local TAG
  if [ "$METHOD" = "full" ]; then TAG="full"; else TAG="${DOM}_${METHOD}_k${KEEP}"; fi
  [ "$QUANT" = q3 ] && TAG="${TAG}_q3"
  [ "$QUANT" = g3 ] && TAG="${TAG}_g3-${DOM}-160k"
  [ "$QUANT" = g2 ] && TAG="${TAG}_g2-${DOM}-160k"
  [ "$HEAL" = kl ]   && TAG="${TAG}_heal-router-200"
  [ "$HEAL" = ce ]   && TAG="${TAG}_heal-ce-router-200"
  [ "$HEAL" = sqat ] && TAG="${TAG}_heal-router+attn+scales+norms-250"

  local MISSING=0
  for b in "$@"; do [ -f "$WORK/eval/$TAG/$b.summary.json" ] || MISSING=1; done
  [ "$MISSING" = 0 ] && { echo "[dsv2lite] $TAG done, skipping"; return 0; }

  echo "---- [dsv2lite] Building $TAG on ($*) ($(date)) ----"
  local CKPT="$CKPT_ROOT/$TAG"
  local CALIB="$WORK/calib/$DOM/$([ "$DOM" = math ] && echo gsm8k_train || echo mbpp_train).jsonl"
  local KFLAG=()
  [ "$METHOD" != "full" ] && KFLAG=(--keep "$WORK/keep/${DOM}_${METHOD}_k${KEEP}.json")
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  if [ "$QUANT" = g3 ] || [ "$QUANT" = g2 ]; then
    local BBITS=${QUANT#g}
    "$HF_PY" -m easyep.gptq --model "$MODEL" "${KFLAG[@]}" --calib "$CALIB" --bits "$BBITS" --max-tokens 160000 --max-len "$MAXLEN" --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  elif [ "$QUANT" = q3 ]; then
    "$HF_PY" -m easyep.quant --model "$MODEL" "${KFLAG[@]}" --bits 3 --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  else
    "$HF_PY" -m easyep.prune --model "$MODEL" "${KFLAG[@]}" --out "$CKPT"
  fi

  local TCACHE="$WORK/teacher/${DOM}__$(basename "$MODEL").pt"
  if [ "$HEAL" = kl ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router --steps 200 --max-len "$MAXLEN" --teacher-cache "$TCACHE" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  elif [ "$HEAL" = ce ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --calib "$CALIB" --loss ce \
      --train router --steps 200 --max-len "$MAXLEN" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  elif [ "$HEAL" = sqat ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router,attn,scales,norms --steps 250 --lr 2e-4 --max-len "$MAXLEN" --teacher-cache "$TCACHE" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  fi

  "$VLLM_PY" -m easyep.generate --model "$CKPT" --benches "$@" --tp "$NGPU" --tag "$TAG" \
    --out-dir "$WORK/eval/$TAG" --max-model-len "$MAXLEN"
  rm -rf "$CKPT"
  echo "---- [dsv2lite] Finished $TAG ($(date)) ----"
}

echo "================ STAGE 3: MATH + OOD CODING + H-SEL + FRONTIER ($(date)) ================"
M2=(gsm8k math500)
ALL4=(gsm8k math500 humaneval mbpp)

run_cfg math easyep    48 none none "${M2[@]}"
run_cfg math easyep    48 none kl   "${M2[@]}"
run_cfg math easyep    32 none none "${ALL4[@]}"
run_cfg math easyep    32 none kl   "${M2[@]}"
run_cfg math gating    32 none none "${M2[@]}"
run_cfg math gating    32 none kl   "${M2[@]}"
run_cfg math gating    32 none ce   "${M2[@]}"
run_cfg math frequency 32 none kl   "${M2[@]}"
run_cfg math random    32 none kl   "${M2[@]}"

run_cfg math full      64 q3 none "${M2[@]}"
run_cfg math full      64 g3 kl   "${M2[@]}"
run_cfg math full      64 g2 sqat "${M2[@]}"
run_cfg math easyep    48 q3 none "${M2[@]}"
run_cfg math easyep    48 g3 kl   "${ALL4[@]}"
run_cfg math easyep    48 g3 sqat "${ALL4[@]}"
run_cfg math easyep    48 g2 sqat "${M2[@]}"
run_cfg math easyep    32 q3 none "${M2[@]}"
run_cfg math easyep    32 g3 kl   "${M2[@]}"
run_cfg math easyep    32 g3 sqat "${M2[@]}"

echo "================ STAGE 4: IN-DOMAIN CODE COMPRESSION ($(date)) ================"
C2=(humaneval mbpp)
run_cfg code easyep    48 none none "${C2[@]}"
run_cfg code easyep    48 q3   none "${C2[@]}"
run_cfg code easyep    48 g3   kl   "${C2[@]}"
run_cfg code easyep    48 g3   sqat "${C2[@]}"
run_cfg code easyep    32 g3   sqat "${C2[@]}"
run_cfg code gating    32 none none "${C2[@]}"
run_cfg code gating    32 none kl   "${C2[@]}"

echo "================ ALL DEEPSEEK-V2-LITE STAGES COMPLETE ($(date)) ================"
