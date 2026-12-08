#!/bin/bash
# Cross-architecture study #4: Mixtral-8x7B (NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO, ungated Apache 2.0).
# 46.7B total / 12.9B active, 8 COARSE experts/layer, top-2, 32 layers (~93 GB bf16 -> ~13-18 GB at 3-bit!).
# Tests whether EASY-EP + Domain GPTQ + Router/Scale-QAT Healing generalizes to coarse-grained Mistral MoEs.
#SBATCH -J mixtral-all
#SBATCH -c 12
#SBATCH --mem=240G
#SBATCH -t 10:00:00
#SBATCH -o /oscar/scratch/%u/easyep_mixtral/logs/%x-%j.out
set -euo pipefail
export MODEL="NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO"
export WORK="/oscar/scratch/${USER}/easyep_mixtral"
source "$HOME/easyep/slurm/common.sh"

mkdir -p "$WORK"/{calib,scores,keep,eval,teacher,logs}
_SHM_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)
if [ "${_SHM_GB:-0}" -ge 120 ]; then
  CKPT_ROOT="/dev/shm/easyep-mixtral-${SLURM_JOB_ID:-$$}"
else
  CKPT_ROOT="${TMPDIR:-/dev/shm}/easyep-mixtral-${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

gen() { "$VLLM_PY" -m easyep.generate --model "$MODEL" --tp "$NGPU" --max-model-len 4096 "$@"; }

if [ -z "${SKIP_PREP:-}" ]; then
echo "================ STAGE 1: CALIB + FULL BASELINE ($(date)) ================"
[ -f "$WORK/calib/math/gsm8k_train.summary.json" ] || \
  gen --benches gsm8k_train --limit 200 --n 1 --save-tokens --tag calib_math --out-dir "$WORK/calib/math"
[ -f "$WORK/eval/full/math500.summary.json" ] || \
  gen --benches gsm8k math500 --tag full --out-dir "$WORK/eval/full"

echo "================ STAGE 2: SCORE + SELECT ($(date)) ================"
[ -f "$WORK/scores/math.npz" ] || \
  "$HF_PY" -m easyep.score --model "$MODEL" --calib "$WORK/calib/math/gsm8k_train.jsonl" --out "$WORK/scores/math.npz"
for M in easyep gating frequency; do
  for K in 6 4; do
    [ -f "$WORK/keep/math_${M}_k${K}.json" ] || \
      "$HF_PY" -m easyep.select --scores "$WORK/scores/math.npz" --method "$M" --keep "$K" \
        --out "$WORK/keep/math_${M}_k${K}.json"
  done
done
fi
[ -n "${ONLY_PREP:-}" ] && { echo "[mixtral] ONLY_PREP done"; exit 0; }

_IDX=0
run_cfg() {
  # run_cfg <method|full> <keep|8> <quant:none|q3|g3|g2> <heal:none|kl|ce|sqat>
  _IDX=$((_IDX + 1))
  [ -n "${SHARD_N:-}" ] && [ $(( (_IDX - 1) % SHARD_N )) -ne "${SHARD_I:-0}" ] && return 0
  local METHOD=$1 KEEP=$2 QUANT=$3 HEAL=$4
  local TAG
  if [ "$METHOD" = "full" ]; then TAG="full"; else TAG="math_${METHOD}_k${KEEP}"; fi
  [ "$QUANT" = q3 ] && TAG="${TAG}_q3"
  [ "$QUANT" = g3 ] && TAG="${TAG}_g3-math-160k"
  [ "$QUANT" = g2 ] && TAG="${TAG}_g2-math-160k"
  [ "$HEAL" = kl ]   && TAG="${TAG}_heal-router-200"
  [ "$HEAL" = ce ]   && TAG="${TAG}_heal-ce-router-200"
  [ "$HEAL" = sqat ] && TAG="${TAG}_heal-router+attn+scales+norms-250"

  if [ -f "$WORK/eval/$TAG/gsm8k.summary.json" ] && [ -f "$WORK/eval/$TAG/math500.summary.json" ]; then
    echo "[mixtral] $TAG done, skipping"; return 0
  fi

  echo "---- [mixtral] Building $TAG ($(date)) ----"
  local CKPT="$CKPT_ROOT/$TAG"
  local CALIB="$WORK/calib/math/gsm8k_train.jsonl"
  local KFLAG=()
  [ "$METHOD" != "full" ] && KFLAG=(--keep "$WORK/keep/math_${METHOD}_k${KEEP}.json")
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  if [ "$QUANT" = g3 ] || [ "$QUANT" = g2 ]; then
    local BBITS=${QUANT#g}
    "$HF_PY" -m easyep.gptq --model "$MODEL" "${KFLAG[@]}" --calib "$CALIB" --bits "$BBITS" --max-tokens 160000 --device auto --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  elif [ "$QUANT" = q3 ]; then
    "$HF_PY" -m easyep.quant --model "$MODEL" "${KFLAG[@]}" --bits 3 --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  else
    "$HF_PY" -m easyep.prune --model "$MODEL" "${KFLAG[@]}" --out "$CKPT"
  fi

  local TCACHE="$WORK/teacher/math__$(basename "$MODEL").pt"
  if [ "$HEAL" = kl ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router --steps 200 --device auto --teacher-device auto --teacher-cache "$TCACHE" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  elif [ "$HEAL" = ce ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --calib "$CALIB" --loss ce \
      --train router --steps 200 --device auto --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  elif [ "$HEAL" = sqat ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router,attn,scales,norms --steps 250 --lr 2e-4 --device auto --teacher-device auto --teacher-cache "$TCACHE" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  fi

  "$VLLM_PY" -m easyep.generate --model "$CKPT" --benches gsm8k math500 --tp "$NGPU" --tag "$TAG" \
    --out-dir "$WORK/eval/$TAG" --max-model-len 4096
  rm -rf "$CKPT"
  echo "---- [mixtral] Finished $TAG ($(date)) ----"
}

echo "================ STAGE 3: COARSE-GRAINED PRUNE + H-SEL + GPTQ + SCALE-QAT ($(date)) ================"
# 25% pruned (6 of 8 experts) + 50% pruned (4 of 8 experts)
run_cfg easyep 6 none none
run_cfg easyep 6 none kl
run_cfg gating 6 none none
run_cfg gating 6 none kl
run_cfg easyep 4 none none
run_cfg easyep 4 none kl
run_cfg gating 4 none none
run_cfg gating 4 none kl
run_cfg gating 4 none ce

# 3-bit & 2-bit compression frontier (full ~93 GB -> k6+3b ~15.4 GB -> k4+3b ~11.1 GB -> k6+2b ~11.0 GB!)
run_cfg full   8 q3 none
run_cfg full   8 g3 kl
run_cfg full   8 g2 sqat
run_cfg easyep 6 q3 none
run_cfg easyep 6 g3 kl
run_cfg easyep 6 g3 sqat
run_cfg easyep 6 g2 sqat
run_cfg easyep 4 g3 sqat

echo "================ ALL MIXTRAL-8x7B STAGES COMPLETE ($(date)) ================"
