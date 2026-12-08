#!/bin/bash
# Cross-architecture study #3: Qwen1.5-MoE-A2.7B-Chat (14.3B total / 2.7B active, 60 routed + 1 SHARED expert, top-4).
# Tests whether our EASY-EP + Domain GPTQ + Router/Scale-QAT Healing pipeline generalizes to shared-expert MoEs!
#SBATCH -J qwen15moe-all
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 08:00:00
#SBATCH -o /oscar/scratch/%u/easyep_q15moe/logs/%x-%j.out
set -euo pipefail
export MODEL="Qwen/Qwen1.5-MoE-A2.7B-Chat"
export WORK="/oscar/scratch/${USER}/easyep_q15moe"
source "$HOME/easyep/slurm/common.sh"

mkdir -p "$WORK"/{calib,scores,keep,eval,teacher,logs}
CKPT_ROOT="/dev/shm/easyep-q15moe-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

gen() { "$VLLM_PY" -m easyep.generate --model "$MODEL" --tp "$NGPU" --max-model-len 4096 "$@"; }

echo "================ STAGE 1: CALIB + FULL BASELINES ($(date)) ================"
[ -f "$WORK/calib/math/gsm8k_train.summary.json" ] || \
  gen --benches gsm8k_train --limit 200 --n 1 --save-tokens --tag calib_math --out-dir "$WORK/calib/math"
[ -f "$WORK/calib/medical/medqa_train.summary.json" ] || \
  gen --benches medqa_train --limit 150 --n 1 --save-tokens --tag calib_medical --out-dir "$WORK/calib/medical"
[ -f "$WORK/eval/full/math500.summary.json" ] || \
  gen --benches gsm8k math500 --tag full --out-dir "$WORK/eval/full"
[ -f "$WORK/eval/full/medqa_test.summary.json" ] || \
  gen --benches medqa_test --tag full --out-dir "$WORK/eval/full"

echo "================ STAGE 2: SCORE + SELECT ($(date)) ================"
for DOM in math medical; do
  B=$([ "$DOM" = math ] && echo gsm8k_train || echo medqa_train)
  [ -f "$WORK/scores/$DOM.npz" ] || \
    "$HF_PY" -m easyep.score --model "$MODEL" --calib "$WORK/calib/$DOM/$B.jsonl" --out "$WORK/scores/$DOM.npz"
  for M in easyep gating frequency random; do
    for K in 45 30 20; do
      [ -f "$WORK/keep/${DOM}_${M}_k${K}.json" ] || \
        "$HF_PY" -m easyep.select --scores "$WORK/scores/$DOM.npz" --method "$M" --keep "$K" \
          --out "$WORK/keep/${DOM}_${M}_k${K}.json"
    done
  done
done

run_cfg() {
  # run_cfg <dom> <method|full> <keep|60> <quant:none|q3|g3|g2> <heal:none|kl|ce|sqat> <benches...>
  local DOM=$1 METHOD=$2 KEEP=$3 QUANT=$4 HEAL=$5; shift 5
  local TAG
  if [ "$METHOD" = "full" ]; then TAG="full"; else TAG="${DOM}_${METHOD}_k${KEEP}"; fi
  [ "$QUANT" = q3 ] && TAG="${TAG}_q3"
  [ "$QUANT" = g3 ] && TAG="${TAG}_g3-${DOM}-160k"
  [ "$QUANT" = g2 ] && TAG="${TAG}_g2-${DOM}-160k"
  [ "$HEAL" = kl ]   && TAG="${TAG}_heal-router-200"
  [ "$HEAL" = ce ]   && TAG="${TAG}_heal-ce-router-200"
  [ "$HEAL" = sqat ] && TAG="${TAG}_heal-router+attn+scales+norms-300"

  local MISSING=0
  for b in "$@"; do [ -f "$WORK/eval/$TAG/$b.summary.json" ] || MISSING=1; done
  [ "$MISSING" = 0 ] && { echo "[q15moe] $TAG done, skipping"; return 0; }

  echo "---- [q15moe] Building $TAG on ($*) ($(date)) ----"
  local CKPT="$CKPT_ROOT/$TAG"
  local CALIB="$WORK/calib/$DOM/$([ "$DOM" = math ] && echo gsm8k_train || echo medqa_train).jsonl"
  local KFLAG=()
  [ "$METHOD" != "full" ] && KFLAG=(--keep "$WORK/keep/${DOM}_${METHOD}_k${KEEP}.json")
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  if [ "$QUANT" = g3 ] || [ "$QUANT" = g2 ]; then
    local BBITS=${QUANT#g}
    "$HF_PY" -m easyep.gptq --model "$MODEL" "${KFLAG[@]}" --calib "$CALIB" --bits "$BBITS" --max-tokens 160000 --out "$CKPT"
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
      --train router --steps 200 --teacher-cache "$TCACHE" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  elif [ "$HEAL" = ce ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --calib "$CALIB" --loss ce \
      --train router --steps 200 --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  elif [ "$HEAL" = sqat ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router,attn,scales,norms --steps 300 --lr 2e-4 --teacher-cache "$TCACHE" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  fi

  "$VLLM_PY" -m easyep.generate --model "$CKPT" --benches "$@" --tp "$NGPU" --tag "$TAG" \
    --out-dir "$WORK/eval/$TAG" --max-model-len 4096
  rm -rf "$CKPT"
  echo "---- [q15moe] Finished $TAG ($(date)) ----"
}

echo "================ STAGE 3: MATH PRUNE + H-SEL + GPTQ + SCALE-QAT ($(date)) ================"
M2=(gsm8k math500)
# Unquantized pruning + H-sel at k45 (25% pruned) & k30 (50% pruned)
run_cfg math easyep    45 none none "${M2[@]}"
run_cfg math easyep    45 none kl   "${M2[@]}"
run_cfg math easyep    30 none none "${M2[@]}"
run_cfg math easyep    30 none kl   "${M2[@]}"
run_cfg math gating    30 none none "${M2[@]}"
run_cfg math gating    30 none kl   "${M2[@]}"
run_cfg math gating    30 none ce   "${M2[@]}"
run_cfg math frequency 30 none kl   "${M2[@]}"
run_cfg math random    30 none kl   "${M2[@]}"

# Compression frontier: RTN vs Domain GPTQ + Heal vs Scale-QAT (3-bit & 2-bit)
run_cfg math full      60 q3 none "${M2[@]}"
run_cfg math full      60 g3 kl   "${M2[@]}"
run_cfg math full      60 g2 sqat "${M2[@]}"
run_cfg math easyep    45 q3 none "${M2[@]}"
run_cfg math easyep    45 g3 kl   "${M2[@]}"
run_cfg math easyep    45 g3 sqat "${M2[@]}"
run_cfg math easyep    45 g2 sqat "${M2[@]}"
run_cfg math easyep    30 q3 none "${M2[@]}"
run_cfg math easyep    30 g3 kl   "${M2[@]}"
run_cfg math easyep    30 g3 sqat "${M2[@]}"
run_cfg math easyep    30 g2 sqat "${M2[@]}"

echo "================ STAGE 4: MEDICAL (k30) ($(date)) ================"
run_cfg medical easyep 30 none none medqa_test
run_cfg medical easyep 30 none kl   medqa_test
run_cfg medical gating 30 none none medqa_test
run_cfg medical gating 30 none kl   medqa_test
run_cfg medical easyep 30 q3   none medqa_test
run_cfg medical easyep 30 g3   sqat medqa_test

echo "================ ALL Qwen1.5-MoE STAGES COMPLETE ($(date)) ================"
