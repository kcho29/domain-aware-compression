#!/bin/bash
# Parameterized multi-domain runner for MiniCPM5-15B-A2.5B (openbmb/MiniCPM5-15B-A2.5B)
# on Oscar native driver-615+ Blackwell GPUs (B200 & RTX Pro 6000 Max-Q) using vllm-nightly.sif.
#
# Clean 5-config comparison per domain (DOM=math|science|medical|code):
#   1. full                     : MiniCPM5-15B-A2.5B BF16                         (30.01 GB)
#   2. minicpm5_2b              : MiniCPM5-2B dense baseline BF16                 ( 5.03 GB)
#   3. ${DOM}_easyep_k80        : EASY-EP 50% prune (K=80/160), BF16              (16.42 GB)
#   4. ${DOM}_easyep_k80_g3_heal: Ours (K=80 + 3-bit Domain GPTQ g128 + Heal)     ( 5.50 GB)
#   5. ${DOM}_easyep_k64_g3_heal: Ours (K=64 + 3-bit Domain GPTQ g128 + Heal)     ( 4.97 GB, brackets 2B!)
#
# Each DOM is 100% file-disjoint and idempotent — all 4 domains can run concurrently on 4 GPUs.
#
# Setup log dir once:
#   mkdir -p /oscar/scratch/$USER/easyep_minicpm5/logs
#
# Launch on driver-615+ Blackwell nodes (prefer B200, or B200|Max-Q; exclude drv575/cuInit nodes):
#   for D in math science medical code; do
#     DOM=$D GPUS="b200|maxq" FORCE=condo \
#       slurm/submit.sh -J "mcpm5-$D" slurm/minicpm5_all.sbatch
#   done
#
#SBATCH -J minicpm5-md
#SBATCH -c 12
#SBATCH --mem=160G
#SBATCH -t 08:00:00
#SBATCH -o /oscar/scratch/%u/easyep_minicpm5/logs/%x-%j.out
set -euo pipefail

: "${DOM:?Set DOM=math|science|medical|code}"

export PROJ="${PROJ:-$HOME/easyep}"
export WORK="/oscar/scratch/${USER}/easyep_minicpm5"
export HF_HOME="${HF_HOME:-/oscar/scratch/${USER}/hf}"
export MODEL="openbmb/MiniCPM5-15B-A2.5B"
export DENSE_MODEL="openbmb/MiniCPM5-2B"
export SIF="${SIF:-$WORK/vllm-nightly.sif}"
export HF_PY="${HF_PY:-/oscar/scratch/${USER}/easyep_qwen4/venv-hf/bin/python}"
export PYTHONPATH="$PROJ/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Twin-job support (submit.sh FORCE=both): first copy to start cancels pending twin.
if [ -n "${TWIN:-}" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
  _twins=$(squeue -h -u "$USER" --name="$SLURM_JOB_NAME" -o "%i %T" | awk -v me="$SLURM_JOB_ID" '$1 != me' || true)
  _pend=$(awk '$2 == "PENDING" {print $1}' <<< "$_twins")
  if [ -n "$_pend" ]; then echo "[minicpm5] twin: cancelling pending copy $_pend"; scancel $_pend || true; fi
  _older=$(awk -v me="$SLURM_JOB_ID" '$2 != "PENDING" && $1 + 0 < me + 0 {print $1}' <<< "$_twins")
  if [ -n "$_older" ]; then echo "[minicpm5] twin $_older already running; exiting"; exit 0; fi
fi

cd "$PROJ"

MAXLEN="${MAXLEN:-32768}"
SCORE_MAXLEN="${SCORE_MAXLEN:-4096}"
GPTQ_MAXLEN="${GPTQ_MAXLEN:-8192}"
HEAL_MAXLEN="${HEAL_MAXLEN:-8192}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
GPU_MEM="${GPU_MEM:-0.90}"
if [ -z "${VLLM_EXTRA:-}" ]; then VLLM_EXTRA='{}'; fi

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
    EVAL_TEMP="${EVAL_TEMP:-0.6}"
    ;;
  *)
    echo "Unknown DOM=$DOM (expected math|science|medical|code)" >&2
    exit 1
    ;;
esac

mkdir -p "$WORK"/{calib/"$DOM",scores,keep,eval,teacher,logs,cache/{xdg,vllm,triton,triton_hf,inductor,inductor_hf,flashinfer}}

_SHM_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)
if [ "${_SHM_GB:-0}" -ge 100 ]; then
  CKPT_ROOT="/dev/shm/easyep-minicpm5-${DOM}-${SLURM_JOB_ID:-$$}"
elif [ -n "${TMPDIR:-}" ]; then
  CKPT_ROOT="$TMPDIR/easyep-minicpm5-${DOM}-${SLURM_JOB_ID:-$$}"
else
  CKPT_ROOT="/dev/shm/easyep-minicpm5-${DOM}-${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${GPU_MEM_MB:-0}" -ge 140000 ]; then
  HF_DEV="${HF_DEV:-cuda}"
  GPTQ_CHUNK="${GPTQ_CHUNK:-64}"
  HEAL_CHUNK="${HEAL_CHUNK:-4096}"
else
  HF_DEV="${HF_DEV:-cuda}"
  GPTQ_CHUNK="${GPTQ_CHUNK:-32}"
  HEAL_CHUNK="${HEAL_CHUNK:-2048}"
fi
export HF_DEV

echo "[minicpm5] host=$(hostname) job=${SLURM_JOB_ID:-local} DOM=$DOM N_EVAL=$N_EVAL TEMP=$EVAL_TEMP GPU_MEM=${GPU_MEM_MB}MiB HF_DEV=$HF_DEV CKPT_ROOT=$CKPT_ROOT $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# Unset host CUDA-12.9 overrides so vllm-nightly.sif uses native CUDA-13.x on driver 615+
unset TRITON_PTXAS_PATH TRITON_PTXAS_BLACKWELL_PATH VLLM_USE_FLASHINFER_SAMPLER LD_LIBRARY_PATH || true

export XDG_CACHE_HOME="$WORK/cache/xdg"
export TRITON_CACHE_DIR="$WORK/cache/triton_hf"
export TORCHINDUCTOR_CACHE_DIR="$WORK/cache/inductor_hf"

# Optional container Python overlay (if datasets/math_verify live outside the SIF)
PY_EXTRAS="${PY_EXTRAS:-}"
if [ -z "$PY_EXTRAS" ]; then
  for _d in "$WORK/py-extras" "$WORK/py312-extras" "$WORK/py314-extras"; do
    if [ -d "$_d" ]; then PY_EXTRAS="$_d"; break; fi
  done
fi

vllm_run() {
  apptainer exec --nv \
    --bind "/oscar/scratch/${USER}:/oscar/scratch/${USER}" \
    --bind "${HOME}:${HOME}" \
    --bind "${CKPT_ROOT}:${CKPT_ROOT}" \
    --env "HF_HOME=$HF_HOME" \
    --env "PYTHONPATH=${PROJ}/src${PY_EXTRAS:+:$PY_EXTRAS}" \
    --env "XDG_CACHE_HOME=$WORK/cache/xdg" \
    --env "VLLM_CACHE_ROOT=$WORK/cache/vllm" \
    --env "TRITON_CACHE_DIR=$WORK/cache/triton" \
    --env "TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor" \
    --env "FLASHINFER_WORKSPACE_BASE=$WORK/cache/flashinfer" \
    --env "VLLM_WORKER_MULTIPROC_METHOD=spawn" \
    --env "VLLM_NO_USAGE_STATS=1" \
    --env "TOKENIZERS_PARALLELISM=false" \
    --env "EASYEP_ATTN=auto" \
    --env "EASYEP_VLLM_EXTRA=$VLLM_EXTRA" \
    "$SIF" python3 -m easyep.generate "$@"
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
KEEP_K80="$WORK/keep/${DOM}_easyep_k80.json"
KEEP_K64="$WORK/keep/${DOM}_easyep_k64.json"
TCACHE="$WORK/teacher/${DOM}__MiniCPM5-15B-A2.5B.pt"

# 1. Full baseline (MiniCPM5-15B-A2.5B, 30.01 GB BF16)
if ! eval_done "$WORK/eval/full" "${EVAL_BENCHES[@]}"; then
  echo "==== [1/6] FULL BASELINE ($MODEL) on (${EVAL_BENCHES[*]}) ($(date)) ===="
  vllm_run \
    --model "$MODEL" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
    --temperature "$EVAL_TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --gpu-mem "$GPU_MEM" \
    --tag full --out-dir "$WORK/eval/full"
else
  echo "[minicpm5] full (${EVAL_BENCHES[*]}) done, skipping"
fi

# 2. Size-matched dense baseline (MiniCPM5-2B, 5.03 GB BF16)
if ! eval_done "$WORK/eval/minicpm5_2b" "${EVAL_BENCHES[@]}"; then
  echo "==== [2/6] DENSE BASELINE ($DENSE_MODEL, 5.03 GB) on (${EVAL_BENCHES[*]}) ($(date)) ===="
  vllm_run \
    --model "$DENSE_MODEL" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
    --temperature "$EVAL_TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --gpu-mem "$GPU_MEM" \
    --tag minicpm5_2b --out-dir "$WORK/eval/minicpm5_2b"
else
  echo "[minicpm5] minicpm5_2b (${EVAL_BENCHES[*]}) done, skipping"
fi

# 3. Calibration + Score + Select (K=80 and K=64)
if [ ! -f "$CALIB_JSONL" ] || [ ! -f "$CALIB_SUM" ]; then
  echo "==== [3a/6] CALIBRATION: $CALIB_BENCH (limit=$CALIB_LIMIT) ($(date)) ===="
  vllm_run \
    --model "$MODEL" --benches "$CALIB_BENCH" --limit "$CALIB_LIMIT" --n 1 --save-tokens \
    --max-model-len "$MAXLEN" --temperature "$EVAL_TEMP" --top-p "$TOP_P" --top-k "$TOP_K" \
    --gpu-mem "$GPU_MEM" --tag "calib_${DOM}" --out-dir "$WORK/calib/${DOM}"
else
  echo "[minicpm5] calibration $CALIB_JSONL done, skipping"
fi

if [ ! -f "$SCORES_NPZ" ]; then
  echo "==== [3b/6] SCORE (max-len=$SCORE_MAXLEN) ($(date)) ===="
  "$HF_PY" -m easyep.score --model "$MODEL" --calib "$CALIB_JSONL" \
    --max-len "$SCORE_MAXLEN" --out "$SCORES_NPZ"
else
  echo "[minicpm5] scores $SCORES_NPZ done, skipping"
fi

if [ ! -f "$KEEP_K80" ]; then
  "$HF_PY" -m easyep.select --scores "$SCORES_NPZ" --method easyep --keep 80 --out "$KEEP_K80"
fi
if [ ! -f "$KEEP_K64" ]; then
  "$HF_PY" -m easyep.select --scores "$SCORES_NPZ" --method easyep --keep 64 --out "$KEEP_K64"
fi

# 4. EASY-EP 50% prune (K=80, BF16, 16.42 GB)
TAG_EP="${DOM}_easyep_k80"
if ! eval_done "$WORK/eval/$TAG_EP" "${EVAL_BENCHES[@]}"; then
  echo "==== [4/6] EASY-EP bf16: $TAG_EP (16.42 GB) ($(date)) ===="
  CKPT="$CKPT_ROOT/$TAG_EP"
  rm -rf "$CKPT"
  mkdir -p "$WORK/eval/$TAG_EP"
  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_K80" --out "$CKPT"
  vllm_run \
    --model "$CKPT" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
    --temperature "$EVAL_TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --gpu-mem "$GPU_MEM" \
    --tag "$TAG_EP" --out-dir "$WORK/eval/$TAG_EP"
  rm -rf "$CKPT"
else
  echo "[minicpm5] $TAG_EP done, skipping"
fi

run_ours() {
  local STEP_LBL="$1" KEEP_K="$2" KEEP_JSON="$3" SIZE_LBL="$4"
  local TAG="${DOM}_easyep_k${KEEP_K}_g3_heal"
  if eval_done "$WORK/eval/$TAG" "${EVAL_BENCHES[@]}"; then
    echo "[minicpm5] $TAG done, skipping"
    return 0
  fi
  echo "==== [${STEP_LBL}] OURS (K=${KEEP_K} + 3-bit GPTQ g128 + Router Heal): $TAG ($SIZE_LBL) ($(date)) ===="
  local PRUNED_TMP="$CKPT_ROOT/${TAG}.pruned"
  local CKPT="$CKPT_ROOT/$TAG"
  rm -rf "$PRUNED_TMP" "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$PRUNED_TMP"
  "$HF_PY" -m easyep.gptq --model "$PRUNED_TMP" --calib "$CALIB_JSONL" \
    --bits 3 --group 128 --max-tokens 160000 --max-len "$GPTQ_MAXLEN" \
    --expert-chunk "$GPTQ_CHUNK" --device "$HF_DEV" --out "$CKPT"
  [ -f "$PRUNED_TMP/easyep_keep.json" ] && cp "$PRUNED_TMP/easyep_keep.json" "$CKPT/"
  rm -rf "$PRUNED_TMP"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"

  "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --teacher-cache "$TCACHE" \
    --calib "$CALIB_JSONL" --loss kl --train router --steps 200 --lr 1e-4 \
    --max-len "$HEAL_MAXLEN" --chunk "$HEAL_CHUNK" --device "$HF_DEV" --teacher-device "$HF_DEV" \
    --out "$CKPT.healed"
  cp "$CKPT.healed/easyep_heal.json" "$WORK/eval/$TAG/"
  rm -rf "$CKPT"

  vllm_run \
    --model "$CKPT.healed" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
    --temperature "$EVAL_TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --gpu-mem "$GPU_MEM" \
    --tag "$TAG" --out-dir "$WORK/eval/$TAG"
  rm -rf "$CKPT.healed"
}

# 5. Ours K=80 (50% prune + 3-bit Domain GPTQ g128 + Router Heal, 5.50 GB)
run_ours "5/6" 80 "$KEEP_K80" "5.50 GB"

# 6. Ours K=64 (60% prune + 3-bit Domain GPTQ g128 + Router Heal, 4.97 GB — beats 5.03 GB MiniCPM5-2B)
run_ours "6/6" 64 "$KEEP_K64" "4.97 GB"

echo "==== [minicpm5] COMPLETE DOM=$DOM ($(date)) ===="
