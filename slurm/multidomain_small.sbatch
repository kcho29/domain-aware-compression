#!/bin/bash
# Parameterized multi-domain runner (Full vs. EASY-EP vs. Ours = 3-bit Domain GPTQ + Router Heal)
# for the 4 smaller/mid MoE architectures: olmoe, moonlight, dsv2lite, mixtral.
# Each (MODEL_KEY, DOM) pair is 100% file-disjoint and idempotent, so all 10 jobs run concurrently!
#
# Usage:
#   MODEL_KEY=olmoe DOM=science FAST=0 FORCE=condo slurm/submit.sh -J olmoe-sci slurm/multidomain_small.sbatch
#SBATCH -J md-small
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 04:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
set -euo pipefail

: "${MODEL_KEY:?Set MODEL_KEY=olmoe|moonlight|dsv2lite|mixtral}"
: "${DOM:?Set DOM=science|medical|code}"

DEV_GPTQ=()
DEV_HEAL=()
case "$MODEL_KEY" in
  olmoe)
    export MODEL="allenai/OLMoE-1B-7B-0125-Instruct"
    export WORK="/oscar/scratch/${USER}/easyep_olmoe"
    KEEP_K=48
    ;;
  moonlight)
    export MODEL="moonshotai/Moonlight-16B-A3B-Instruct"
    export WORK="/oscar/scratch/${USER}/easyep_moonlight"
    export EASYEP_ATTN="${EASYEP_ATTN:-TRITON_MLA}"
    KEEP_K=48
    ;;
  dsv2lite)
    export MODEL="deepseek-ai/DeepSeek-V2-Lite-Chat"
    export WORK="/oscar/scratch/${USER}/easyep_dsv2lite"
    export EASYEP_ATTN="${EASYEP_ATTN:-TRITON_MLA}"
    KEEP_K=48
    ;;
  mixtral)
    export MODEL="NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO"
    export WORK="/oscar/scratch/${USER}/easyep_mixtral"
    KEEP_K=6
    DEV_GPTQ=(--device auto)
    DEV_HEAL=(--device auto --teacher-device auto)
    ;;
  *)
    echo "Unknown MODEL_KEY=$MODEL_KEY" >&2; exit 1
    ;;
esac

case "$DOM" in
  science)
    CALIB_BENCH="gpqa_main_nodiamond"
    CALIB_LIMIT=200
    EVAL_BENCHES=(gpqa_diamond)
    ;;
  medical)
    CALIB_BENCH="medqa_train"
    CALIB_LIMIT=200
    EVAL_BENCHES=(medqa_test)
    ;;
  code)
    CALIB_BENCH="mbpp_train"
    CALIB_LIMIT=120
    EVAL_BENCHES=(humaneval mbpp)
    ;;
  *)
    echo "Unknown DOM=$DOM" >&2; exit 1
    ;;
esac

source "$HOME/easyep/slurm/common.sh"

mkdir -p "$WORK"/{calib/"$DOM",scores,keep,eval,teacher,logs}
_SHM_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)
if [ "${_SHM_GB:-0}" -ge 120 ]; then
  CKPT_ROOT="/dev/shm/easyep-${MODEL_KEY}-${DOM}-${SLURM_JOB_ID:-$$}"
else
  CKPT_ROOT="${TMPDIR:-/dev/shm}/easyep-${MODEL_KEY}-${DOM}-${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

MAXLEN=4096
CALIB_JSONL="$WORK/calib/${DOM}/${CALIB_BENCH}.jsonl"
KEEP_JSON="$WORK/keep/${DOM}_easyep_k${KEEP_K}.json"
TCACHE="$WORK/teacher/${DOM}__$(basename "$MODEL").pt"

echo "==== [md-small] MODEL=$MODEL_KEY ($MODEL) DOM=$DOM K=$KEEP_K NGPU=$NGPU CKPT_ROOT=$CKPT_ROOT ($(date)) ===="

# 1. Calibration token generation (skip if already exists)
if [ ! -f "$CALIB_JSONL" ]; then
  echo "---- [1/4] Calib gen: $CALIB_BENCH (limit=$CALIB_LIMIT) ($(date)) ----"
  "$VLLM_PY" -m easyep.generate --model "$MODEL" --tp "$NGPU" --max-model-len "$MAXLEN" \
    --benches "$CALIB_BENCH" --limit "$CALIB_LIMIT" --n 1 --save-tokens \
    --tag "calib_${DOM}" --out-dir "$WORK/calib/${DOM}"
fi

# 2. Full baseline eval on this domain's benchmarks (n=1 matching existing small-model evals)
MISSING_FULL=0
for b in "${EVAL_BENCHES[@]}"; do [ -f "$WORK/eval/full/${b}.summary.json" ] || MISSING_FULL=1; done
if [ "$MISSING_FULL" = 1 ]; then
  echo "---- [1b/4] Full baseline eval on (${EVAL_BENCHES[*]}) ($(date)) ----"
  "$VLLM_PY" -m easyep.generate --model "$MODEL" --tp "$NGPU" --max-model-len "$MAXLEN" \
    --benches "${EVAL_BENCHES[@]}" --n 1 --tag full --out-dir "$WORK/eval/full"
fi

# 3. Score + Select (EASY-EP)
if [ ! -f "$WORK/scores/${DOM}.npz" ]; then
  echo "---- [2/4] Scoring experts on $CALIB_JSONL ($(date)) ----"
  "$HF_PY" -m easyep.score --model "$MODEL" --calib "$CALIB_JSONL" --out "$WORK/scores/${DOM}.npz"
fi
if [ ! -f "$KEEP_JSON" ]; then
  "$HF_PY" -m easyep.select --scores "$WORK/scores/${DOM}.npz" --method easyep --keep "$KEEP_K" --out "$KEEP_JSON"
fi

# 4. EASY-EP (pruning only, bf16)
TAG_EP="${DOM}_easyep_k${KEEP_K}"
MISSING_EP=0
for b in "${EVAL_BENCHES[@]}"; do [ -f "$WORK/eval/$TAG_EP/${b}.summary.json" ] || MISSING_EP=1; done
if [ "$MISSING_EP" = 1 ]; then
  echo "---- [3/4] EASY-EP bf16: $TAG_EP ($(date)) ----"
  CKPT="$CKPT_ROOT/$TAG_EP"
  rm -rf "$CKPT"
  mkdir -p "$WORK/eval/$TAG_EP"
  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$CKPT"
  "$VLLM_PY" -m easyep.generate --model "$CKPT" --tp "$NGPU" --max-model-len "$MAXLEN" \
    --benches "${EVAL_BENCHES[@]}" --n 1 --tag "$TAG_EP" --out-dir "$WORK/eval/$TAG_EP"
  rm -rf "$CKPT"
fi

# 5. Ours: EASY-EP + 3-bit Domain GPTQ + 200-step KL Router Heal
TAG_OURS="${DOM}_easyep_k${KEEP_K}_g3-${DOM}-160k_heal-router-200"
MISSING_OURS=0
for b in "${EVAL_BENCHES[@]}"; do [ -f "$WORK/eval/$TAG_OURS/${b}.summary.json" ] || MISSING_OURS=1; done
if [ "$MISSING_OURS" = 1 ]; then
  echo "---- [4/4] Ours (3-bit GPTQ + Router Heal): $TAG_OURS ($(date)) ----"
  CKPT="$CKPT_ROOT/$TAG_OURS"
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG_OURS"
  "$HF_PY" -m easyep.gptq --model "$MODEL" --keep "$KEEP_JSON" --calib "$CALIB_JSONL" \
    --bits 3 --max-tokens 160000 --max-len "$MAXLEN" "${DEV_GPTQ[@]}" --out "$CKPT"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG_OURS/"
  "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB_JSONL" \
    --loss kl --train router --steps 200 --max-len "$MAXLEN" --teacher-cache "$TCACHE" \
    "${DEV_HEAL[@]}" --out "$CKPT.healed"
  rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
  cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG_OURS/"
  "$VLLM_PY" -m easyep.generate --model "$CKPT" --tp "$NGPU" --max-model-len "$MAXLEN" \
    --benches "${EVAL_BENCHES[@]}" --n 1 --tag "$TAG_OURS" --out-dir "$WORK/eval/$TAG_OURS"
  rm -rf "$CKPT"
fi

echo "==== [md-small] COMPLETE $MODEL_KEY / $DOM ($(date)) ===="
