#!/bin/bash
# Parameterized multi-domain runner for Qwen3-235B-A22B (470 GB BF16 -> 49.5 GB Ours, 9.5x compression)
# comparing Full (470 GB) vs EASY-EP K=48 (189 GB) vs Ours K=48 3-bit Domain GPTQ + Router Heal (49.5 GB)
# across DOM=medical|science|code (Math already completed in runs/q235/).
#
# Efficiency optimizations:
# - Each DOM is 100% file-disjoint & idempotent -> run all 3 domains concurrently on 4x B200 (720 GB) or 8x Max-Q (768 GB).
# - For DOM=medical, full/calib/scores/keep/teacher are ALREADY cached in $WORK -> needs only 189 GB (4x Max-Q or 4x B200!).
# - Prunes to K=48 (189 GB) FIRST before GPTQ (bit-exact to --keep on 470 GB, 2.5x faster & zero CPU offload).
#
# Usage:
#   DOM=science GPUS=b200 FORCE=condo slurm/submit.sh -J q235-sci --gres=gpu:4 --mem=240G -t 08:00:00 slurm/q235_multidomain.sbatch
#   DOM=code    GPUS=b200 FORCE=condo slurm/submit.sh -J q235-code --gres=gpu:4 --mem=240G -t 06:00:00 slurm/q235_multidomain.sbatch
#   DOM=medical GPUS="b200|maxq" FORCE=condo slurm/submit.sh -J q235-med --gres=gpu:4 --mem=240G -t 04:00:00 slurm/q235_multidomain.sbatch
#
#SBATCH -J q235-md
#SBATCH -c 16
#SBATCH --mem=240G
#SBATCH -t 08:00:00
#SBATCH -o /oscar/scratch/%u/easyep235/logs/%x-%j.out
set -euo pipefail

: "${DOM:?Set DOM=medical|science|code}"

source "$HOME/easyep/slurm/q235.env"
source "$HOME/easyep/slurm/common.sh"
[ "$MODEL" = Qwen/Qwen3-235B-A22B ] || { echo "MODEL mismatch: $MODEL"; exit 1; }

# On NVLink B200 multi-GPU, FlashInfer MNNVL allreduce tries to JIT-compile via ninja (absent on Oscar).
# Use node-local /tmp for Triton/Inductor caches to prevent NFS stale-file-handle collisions across TP workers.
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0
export TRITON_CACHE_DIR="/tmp/triton_${USER}_${SLURM_JOB_ID:-$$}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_${USER}_${SLURM_JOB_ID:-$$}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

KEEP_K="${KEEP_K:-48}"
SKIP_EP="${SKIP_EP:-0}"
CKPT_USE_JOBTMP="${CKPT_USE_JOBTMP:-1}"
SCORE_MAXLEN="${SCORE_MAXLEN:-4096}"
GPTQ_MAXLEN="${GPTQ_MAXLEN:-8192}"
HEAL_MAXLEN="${HEAL_MAXLEN:-8192}"
GPTQ_CHUNK="${GPTQ_CHUNK:-32}"
HEAL_CHUNK="${HEAL_CHUNK:-4096}"

case "$DOM" in
  medical)
    CALIB_BENCH="medqa_train"
    CALIB_LIMIT=25
    EVAL_BENCHES=(medqa_test)
    N_EVAL="${N_EVAL:-1}"
    EVAL_TEMP="${EVAL_TEMP:-0.6}"
    ;;
  science)
    CALIB_BENCH="gpqa_main_nodiamond"
    CALIB_LIMIT=25
    EVAL_BENCHES=(gpqa_diamond)
    N_EVAL="${N_EVAL:-4}"
    EVAL_TEMP="${EVAL_TEMP:-0.6}"
    ;;
  code)
    CALIB_BENCH="lcb_v3"
    CALIB_LIMIT=25
    EVAL_BENCHES=(humaneval mbpp)
    N_EVAL="${N_EVAL:-1}"
    EVAL_TEMP="${EVAL_TEMP:-0.2}"
    ;;
  *)
    echo "Unknown DOM=$DOM (expected medical|science|code)" >&2
    exit 1
    ;;
esac

mkdir -p "$WORK"/{calib/"$DOM",scores,keep,eval,teacher,logs}

# Pick checkpoint scratch dir: prefer /jobtmp/$USER (GPFS, not counted against Slurm --mem cgroup!)
# so K=64/80/96 checkpoints (244-357 GB) never trigger host-RAM cgroup OOM.
JOBTMP_BASE="/jobtmp/${USER}"
if [ "$CKPT_USE_JOBTMP" = "1" ] && [ -d "$JOBTMP_BASE" ] && [ -w "$JOBTMP_BASE" ]; then
  CKPT_ROOT="${JOBTMP_BASE}/easyep235-${DOM}-k${KEEP_K}-${SLURM_JOB_ID:-$$}"
elif [ -n "${TMPDIR:-}" ] && [ -w "${TMPDIR:-}" ]; then
  CKPT_ROOT="$TMPDIR/easyep235-${DOM}-k${KEEP_K}-${SLURM_JOB_ID:-$$}"
else
  CKPT_ROOT="/dev/shm/easyep235-${DOM}-k${KEEP_K}-${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

echo "[q235-md] host=$(hostname) job=${SLURM_JOB_ID:-local} DOM=$DOM K=$KEEP_K NGPU=$NGPU N_EVAL=$N_EVAL TEMP=$EVAL_TEMP CKPT_ROOT=$CKPT_ROOT $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

eval_done() {
  local dir="$1"; shift
  local b
  for b in "$@"; do
    [ -f "$dir/${b}.summary.json" ] || return 1
  done
  return 0
}

vllm_run() {
  "$VLLM_PY" -m easyep.generate --tp "$NGPU" --temperature "$EVAL_TEMP" "$@"
}

CALIB_JSONL="$WORK/calib/${DOM}/${CALIB_BENCH}.jsonl"
CALIB_SUM="$WORK/calib/${DOM}/${CALIB_BENCH}.summary.json"
SCORES_NPZ="$WORK/scores/${DOM}.npz"
KEEP_JSON="$WORK/keep/${DOM}_easyep_k${KEEP_K}.json"
TCACHE="$WORK/teacher/${DOM}__$(basename "$MODEL").pt"

# 1. Full baseline (470.2 GB BF16)
if ! eval_done "$WORK/eval/full" "${EVAL_BENCHES[@]}"; then
  echo "==== [1/4] FULL BASELINE ($MODEL, 470.2 GB) on (${EVAL_BENCHES[*]}) ($(date)) ===="
  vllm_run --model "$MODEL" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" \
    --tag full --out-dir "$WORK/eval/full"
else
  echo "[q235-md] full (${EVAL_BENCHES[*]}) already done, skipping"
fi

# 2. Calibration + Score + Select (K=48/128)
if [ ! -f "$CALIB_JSONL" ] || [ ! -f "$CALIB_SUM" ]; then
  echo "==== [2a/4] CALIBRATION: $CALIB_BENCH (limit=$CALIB_LIMIT) ($(date)) ===="
  vllm_run --model "$MODEL" --benches "$CALIB_BENCH" --limit "$CALIB_LIMIT" --n 1 --save-tokens \
    --tag "calib_${DOM}" --out-dir "$WORK/calib/${DOM}"
else
  echo "[q235-md] calibration $CALIB_JSONL already done, skipping"
fi

if [ ! -f "$SCORES_NPZ" ]; then
  echo "==== [2b/4] SCORE (max-len=$SCORE_MAXLEN) ($(date)) ===="
  "$HF_PY" -m easyep.score --model "$MODEL" --calib "$CALIB_JSONL" \
    --max-len "$SCORE_MAXLEN" --out "$SCORES_NPZ"
else
  echo "[q235-md] scores $SCORES_NPZ already done, skipping"
fi

if [ ! -f "$KEEP_JSON" ]; then
  "$HF_PY" -m easyep.select --scores "$SCORES_NPZ" --method easyep --keep "$KEEP_K" --out "$KEEP_JSON"
fi

# 3. EASY-EP BF16 (skippable via SKIP_EP=1 for K-sweeps)
TAG_EP="${DOM}_easyep_k${KEEP_K}"
if [ "$SKIP_EP" = "1" ]; then
  echo "[q235-md] SKIP_EP=1 -> skipping $TAG_EP"
elif ! eval_done "$WORK/eval/$TAG_EP" "${EVAL_BENCHES[@]}"; then
  echo "==== [3/4] EASY-EP bf16: $TAG_EP (K=$KEEP_K) ($(date)) ===="
  CKPT="$CKPT_ROOT/$TAG_EP"
  rm -rf "$CKPT"
  mkdir -p "$WORK/eval/$TAG_EP"
  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$CKPT"
  vllm_run --model "$CKPT" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" \
    --tag "$TAG_EP" --out-dir "$WORK/eval/$TAG_EP"
  rm -rf "$CKPT"
else
  echo "[q235-md] $TAG_EP already done, skipping"
fi

# 4. Ours: K=$KEEP_K + 3-bit Domain GPTQ + 200-step Router Heal
TAG_OURS="${DOM}_easyep_k${KEEP_K}_g3-${DOM}-160k_heal-router-200"
if ! eval_done "$WORK/eval/$TAG_OURS" "${EVAL_BENCHES[@]}"; then
  echo "==== [4/4] OURS (K=$KEEP_K + 3-bit Domain GPTQ + Router Heal): $TAG_OURS ($(date)) ===="
  PRUNED_TMP="$CKPT_ROOT/${TAG_OURS}.pruned"
  CKPT="$CKPT_ROOT/$TAG_OURS"
  rm -rf "$PRUNED_TMP" "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG_OURS"

  # Prune first (189 GB) -> bit-exact GPTQ on kept experts, 2.5x faster & fits cleanly on 4x B200 / 4x Max-Q
  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$PRUNED_TMP"
  "$HF_PY" -m easyep.gptq --model "$PRUNED_TMP" --calib "$CALIB_JSONL" \
    --bits 3 --group 128 --max-tokens 160000 --max-len "$GPTQ_MAXLEN" \
    --expert-chunk "$GPTQ_CHUNK" --device auto --out "$CKPT"
  [ -f "$PRUNED_TMP/easyep_keep.json" ] && cp "$PRUNED_TMP/easyep_keep.json" "$CKPT/"
  rm -rf "$PRUNED_TMP"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG_OURS/"

  "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --teacher-cache "$TCACHE" \
    --calib "$CALIB_JSONL" --loss kl --train router --steps 200 \
    --max-len "$HEAL_MAXLEN" --chunk "$HEAL_CHUNK" --device auto --teacher-device auto \
    --out "$CKPT.healed"
  cp "$CKPT.healed/easyep_heal.json" "$WORK/eval/$TAG_OURS/"
  rm -rf "$CKPT"

  vllm_run --model "$CKPT.healed" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" \
    --tag "$TAG_OURS" --out-dir "$WORK/eval/$TAG_OURS"
  rm -rf "$CKPT.healed"
else
  echo "[q235-md] $TAG_OURS already done, skipping"
fi

echo "==== [q235-md] COMPLETE DOM=$DOM ($(date)) ===="
