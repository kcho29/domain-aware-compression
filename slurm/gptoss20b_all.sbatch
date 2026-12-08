#!/bin/bash
# Parameterized multi-domain runner for GPT-OSS-20B (openai/gpt-oss-20b)
# on Oscar B200 / H100 / RTX Pro 6000 Max-Q GPUs using native .venv-vllm (CUDA 12.9) + venv-hf (transformers 5.26).
#
# Clean 3-way comparison per domain (DOM=math|science|medical|code):
#   1. full                     : openai/gpt-oss-20b native MXFP4                 (13.76 GB)
#   2. ${DOM}_easyep_k16        : EASY-EP 50% prune (K=16/32), native MXFP4       ( 8.68 GB)
#   3. ${DOM}_easyep_k16_g3_heal: Ours (K=16 + 3-bit Domain GPTQ g64 + Heal)      ( 7.54 GB)
#
# Each DOM is 100% file-disjoint and idempotent — all 4 domains can run concurrently on 4 GPUs.
#
# Setup log dir once:
#   mkdir -p /oscar/scratch/$USER/easyep_gptoss20b/logs
#
# Launch on ANY B200 / H100 / Max-Q node:
#   for D in math science medical code; do
#     DOM=$D GPUS="b200|h100|maxq" FORCE=condo \
#       slurm/submit.sh -J "gptoss-$D" slurm/gptoss20b_all.sbatch
#   done
#
#SBATCH -J gptoss20b-md
#SBATCH -c 12
#SBATCH --mem=160G
#SBATCH -t 08:00:00
#SBATCH -o /oscar/scratch/%u/easyep_gptoss20b/logs/%x-%j.out
set -euo pipefail

: "${DOM:?Set DOM=math|science|medical|code}"

export PROJ="${PROJ:-$HOME/easyep}"
export WORK="/oscar/scratch/${USER}/easyep_gptoss20b"
export HF_HOME="${HF_HOME:-/oscar/scratch/${USER}/hf}"
export MODEL="openai/gpt-oss-20b"

# Source common.sh for twin-job handling, GPU CUDA pre-check, VLLM_PY, TRITON_PTXAS_PATH (B200 CUDA 12.9),
# VLLM_USE_FLASHINFER_SAMPLER=0, VLLM_WORKER_MULTIPROC_METHOD=spawn, and NGPU.
source "$PROJ/slurm/common.sh"

# Override HF_PY to transformers 5.26 (Mxfp4Config(dequantize=True) + flex_attention)
HF_PY="${GPTOSS_HF_PY:-/oscar/scratch/${USER}/easyep_qwen4/venv-hf/bin/python}"
export PYTHONPATH="$PROJ/src:${PYTHONPATH:-}"
# Attention sinks in gpt-oss-20b work natively on TRITON_ATTN (avoids missing FlashInfer on Oscar)
export EASYEP_ATTN="${EASYEP_ATTN:-TRITON_ATTN}"

MAXLEN="${MAXLEN:-32768}"
SCORE_MAXLEN="${SCORE_MAXLEN:-4096}"
GPTQ_MAXLEN="${GPTQ_MAXLEN:-8192}"
HEAL_MAXLEN="${HEAL_MAXLEN:-8192}"
EFFORT="${EFFORT:-medium}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:--1}"
GPU_MEM="${GPU_MEM:-0.90}"
KEEP_K=16

case "$DOM" in
  math)
    CALIB_BENCH="aime23"
    CALIB_LIMIT=30
    EVAL_BENCHES=(aime24 aime25 hmmt25)
    N_EVAL="${N_EVAL:-4}"
    EVAL_TEMP="${EVAL_TEMP:-1.0}"
    ;;
  science)
    CALIB_BENCH="gpqa_main_nodiamond"
    CALIB_LIMIT=25
    EVAL_BENCHES=(gpqa_diamond)
    N_EVAL="${N_EVAL:-4}"
    EVAL_TEMP="${EVAL_TEMP:-1.0}"
    ;;
  medical)
    CALIB_BENCH="medqa_train"
    CALIB_LIMIT=100
    EVAL_BENCHES=(medqa_test)
    N_EVAL="${N_EVAL:-1}"
    EVAL_TEMP="${EVAL_TEMP:-1.0}"
    ;;
  code)
    CALIB_BENCH="lcb_v3"
    CALIB_LIMIT=25
    EVAL_BENCHES=(humaneval mbpp)
    N_EVAL="${N_EVAL:-1}"
    EVAL_TEMP="${EVAL_TEMP:-1.0}"
    ;;
  *)
    echo "Unknown DOM=$DOM (expected math|science|medical|code)" >&2
    exit 1
    ;;
esac

mkdir -p "$WORK"/{calib/"$DOM",scores,keep,eval,teacher,logs,cache/{xdg,vllm,triton,inductor}}
export XDG_CACHE_HOME="$WORK/cache/xdg"
export VLLM_CACHE_ROOT="$WORK/cache/vllm"
export TRITON_CACHE_DIR="$WORK/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$WORK/cache/inductor"

_SHM_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)
if [ "${_SHM_GB:-0}" -ge 100 ]; then
  CKPT_ROOT="/dev/shm/easyep-gptoss20b-${DOM}-${SLURM_JOB_ID:-$$}"
elif [ -n "${TMPDIR:-}" ]; then
  CKPT_ROOT="$TMPDIR/easyep-gptoss20b-${DOM}-${SLURM_JOB_ID:-$$}"
else
  CKPT_ROOT="/dev/shm/easyep-gptoss20b-${DOM}-${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${GPU_MEM_MB:-0}" -ge 140000 ]; then
  HF_DEV="${HF_DEV:-cuda}"
  GPTQ_CHUNK="${GPTQ_CHUNK:-16}"
  HEAL_CHUNK="${HEAL_CHUNK:-4096}"
else
  HF_DEV="${HF_DEV:-cuda}"
  GPTQ_CHUNK="${GPTQ_CHUNK:-8}"
  HEAL_CHUNK="${HEAL_CHUNK:-2048}"
fi
export HF_DEV

echo "[gptoss20b] host=$(hostname) job=${SLURM_JOB_ID:-local} DOM=$DOM K=$KEEP_K N_EVAL=$N_EVAL EFFORT=$EFFORT TEMP=$EVAL_TEMP GPU_MEM=${GPU_MEM_MB}MiB HF_DEV=$HF_DEV CKPT_ROOT=$CKPT_ROOT $(date)"

vllm_run() {
  "$VLLM_PY" -m easyep.generate --tp "$NGPU" \
    --max-model-len "$MAXLEN" --temperature "$EVAL_TEMP" --top-p "$TOP_P" --top-k "$TOP_K" \
    --reasoning-effort "$EFFORT" --gpu-mem "$GPU_MEM" "$@"
}

eval_done() {
  local dir="$1"; shift
  local b
  for b in "$@"; do
    [ -f "$dir/${b}.summary.json" ] || return 1
  done
  return 0
}

CALIB_JSONL="$WORK/calib/${DOM}/${CALIB_BENCH}.jsonl"
CALIB_SUM="$WORK/calib/${DOM}/${CALIB_BENCH}.summary.json"
SCORES_NPZ="$WORK/scores/${DOM}.npz"
KEEP_JSON="$WORK/keep/${DOM}_easyep_k${KEEP_K}.json"
TCACHE="$WORK/teacher/${DOM}__gpt-oss-20b.pt"

# 1. Full baseline (native MXFP4, 13.76 GB)
if ! eval_done "$WORK/eval/full" "${EVAL_BENCHES[@]}"; then
  echo "==== [1/4] FULL BASELINE ($MODEL, 13.76 GB MXFP4) on (${EVAL_BENCHES[*]}) ($(date)) ===="
  vllm_run --model "$MODEL" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" \
    --tag full --out-dir "$WORK/eval/full"
else
  echo "[gptoss20b] full (${EVAL_BENCHES[*]}) done, skipping"
fi

# 2. Calibration + Score + Select (K=16 = 50% of 32 experts)
if [ ! -f "$CALIB_JSONL" ] || [ ! -f "$CALIB_SUM" ]; then
  echo "==== [2a/4] CALIBRATION: $CALIB_BENCH (limit=$CALIB_LIMIT) ($(date)) ===="
  vllm_run --model "$MODEL" --benches "$CALIB_BENCH" --limit "$CALIB_LIMIT" --n 1 --save-tokens \
    --tag "calib_${DOM}" --out-dir "$WORK/calib/${DOM}"
else
  echo "[gptoss20b] calibration $CALIB_JSONL done, skipping"
fi

if [ ! -f "$SCORES_NPZ" ]; then
  echo "==== [2b/4] SCORE (max-len=$SCORE_MAXLEN) ($(date)) ===="
  "$HF_PY" -m easyep.score --model "$MODEL" --calib "$CALIB_JSONL" \
    --max-len "$SCORE_MAXLEN" --out "$SCORES_NPZ"
else
  echo "[gptoss20b] scores $SCORES_NPZ done, skipping"
fi

if [ ! -f "$KEEP_JSON" ]; then
  "$HF_PY" -m easyep.select --scores "$SCORES_NPZ" --method easyep --keep "$KEEP_K" --out "$KEEP_JSON"
fi

# 3. EASY-EP 50% prune (K=16, native MXFP4 sliced directly, 8.68 GB)
TAG_EP="${DOM}_easyep_k${KEEP_K}"
if ! eval_done "$WORK/eval/$TAG_EP" "${EVAL_BENCHES[@]}"; then
  echo "==== [3/4] EASY-EP native MXFP4: $TAG_EP (8.68 GB) ($(date)) ===="
  CKPT="$CKPT_ROOT/$TAG_EP"
  rm -rf "$CKPT"
  mkdir -p "$WORK/eval/$TAG_EP"
  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$CKPT"
  vllm_run --model "$CKPT" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" \
    --tag "$TAG_EP" --out-dir "$WORK/eval/$TAG_EP"
  rm -rf "$CKPT"
else
  echo "[gptoss20b] $TAG_EP done, skipping"
fi

# 4. Ours: K=16 + 3-bit Domain GPTQ (group=64) + 200-step KL Router Heal (7.54 GB)
TAG_OURS="${DOM}_easyep_k${KEEP_K}_g3_heal"
if ! eval_done "$WORK/eval/$TAG_OURS" "${EVAL_BENCHES[@]}"; then
  echo "==== [4/4] OURS (K=${KEEP_K} + 3-bit GPTQ g64 + Router Heal): $TAG_OURS (7.54 GB) ($(date)) ===="
  PRUNED_TMP="$CKPT_ROOT/${TAG_OURS}.pruned"
  CKPT="$CKPT_ROOT/$TAG_OURS"
  rm -rf "$PRUNED_TMP" "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG_OURS"

  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$PRUNED_TMP"
  "$HF_PY" -m easyep.gptq --model "$PRUNED_TMP" --calib "$CALIB_JSONL" \
    --bits 3 --group 64 --max-tokens 160000 --max-len "$GPTQ_MAXLEN" \
    --expert-chunk "$GPTQ_CHUNK" --device "$HF_DEV" --out "$CKPT"
  [ -f "$PRUNED_TMP/easyep_keep.json" ] && cp "$PRUNED_TMP/easyep_keep.json" "$CKPT/"
  rm -rf "$PRUNED_TMP"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG_OURS/"

  "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --teacher-cache "$TCACHE" \
    --calib "$CALIB_JSONL" --loss kl --train router --steps 200 --lr 1e-4 \
    --max-len "$HEAL_MAXLEN" --chunk "$HEAL_CHUNK" --device "$HF_DEV" --teacher-device "$HF_DEV" \
    --out "$CKPT.healed"
  cp "$CKPT.healed/easyep_heal.json" "$WORK/eval/$TAG_OURS/"
  rm -rf "$CKPT"

  vllm_run --model "$CKPT.healed" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" \
    --tag "$TAG_OURS" --out-dir "$WORK/eval/$TAG_OURS"
  rm -rf "$CKPT.healed"
else
  echo "[gptoss20b] $TAG_OURS done, skipping"
fi

echo "==== [gptoss20b] COMPLETE DOM=$DOM ($(date)) ===="
