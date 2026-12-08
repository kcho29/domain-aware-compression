#!/bin/bash
# Qwen4-35B-A3B full competition-math compression study on Oscar native driver-615+ Blackwell GPUs (B200 & RTX Pro 6000).
# Automatically adapts HF device_map / chunk sizes to GPU VRAM (>=140 GB B200 vs 96 GB RTX Pro 6000) and shares
# persistent FlashInfer/Triton caches so every GPU runs at full utilization with zero wasted compile time.
#
# All steps are idempotent (skip any finished summary/file).
#
#SBATCH -J qwen4-all
#SBATCH -c 12
#SBATCH --mem=180G
#SBATCH -t 08:00:00
#SBATCH -o /oscar/scratch/%u/easyep_qwen4/logs/%x-%j.out
set -euo pipefail

export PROJ="${PROJ:-$HOME/easyep}"
export WORK="/oscar/scratch/${USER}/easyep_qwen4"
export HF_HOME="/oscar/scratch/${USER}/hf"
export MODEL="Qwen/Qwen4-35B-A3B"
export MODEL_FP8="Qwen/Qwen4-35B-A3B-FP8"
export SIF="$WORK/vllm-qwen4.sif"
export HF_PY="$WORK/venv-hf/bin/python"
export PY314_EXTRAS="$WORK/py314-extras"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

N_EVAL="${N_EVAL:-8}"
MAXLEN="${MAXLEN:-32768}"
HEAL_MAXLEN="${HEAL_MAXLEN:-8192}"
BENCHES=(aime24 aime25 hmmt25)

mkdir -p "$WORK"/{calib/math,scores,keep,eval,teacher,logs,cache/{xdg,vllm,triton,triton_hf,inductor,inductor_hf,flashinfer}}

_SHM_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)
if [ "${_SHM_GB:-0}" -ge 120 ]; then
  CKPT_ROOT="/dev/shm/easyep-qwen4-${SLURM_JOB_ID:-$$}"
elif [ -n "${TMPDIR:-}" ]; then
  CKPT_ROOT="$TMPDIR/easyep-qwen4-${SLURM_JOB_ID:-$$}"
else
  CKPT_ROOT="/dev/shm/easyep-qwen4-${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${GPU_MEM_MB:-0}" -ge 140000 ]; then
  HF_DEV="cuda"
  GPTQ_CHUNK=128
  HEAL_CHUNK=4096
else
  # On 96 GB RTX Pro 6000 Blackwell, device_map="auto" uses Qwen4's _no_placement_params to keep the 41 GB PLE
  # table in host RAM while placing all 70 GB of text weights on GPU 0.
  HF_DEV="auto"
  GPTQ_CHUNK=32
  HEAL_CHUNK=2048
fi
export HF_DEV

echo "[qwen4] host=$(hostname) job=${SLURM_JOB_ID:-local} SHARD=${SHARD_I:-all}/${SHARD_N:-1} N_EVAL=$N_EVAL GPU_MEM=${GPU_MEM_MB}MiB HF_DEV=$HF_DEV GPTQ_CHUNK=$GPTQ_CHUNK CKPT_ROOT=$CKPT_ROOT $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# Unset host CUDA-12.9 overrides so vllm-qwen4.sif uses native CUDA-13.2 + FlashInfer on driver 615+
unset TRITON_PTXAS_PATH TRITON_PTXAS_BLACKWELL_PATH VLLM_USE_FLASHINFER_SAMPLER LD_LIBRARY_PATH || true

# Persistent HF-env caches on scratch (keep $HOME untouched & share compiled kernels across parallel shards)
export XDG_CACHE_HOME="$WORK/cache/xdg"
export TRITON_CACHE_DIR="$WORK/cache/triton_hf"
export TORCHINDUCTOR_CACHE_DIR="$WORK/cache/inductor_hf"

VLLM_EXTRA_PRUNED='{"language_model_only": true, "kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}}'
VLLM_EXTRA_MTP='{"language_model_only": true, "kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}, "speculative_config": {"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": true}}'

vllm_run() {
  local EXTRA_JSON="$1"; shift
  apptainer exec --nv \
    --bind "/oscar/scratch/${USER}:/oscar/scratch/${USER}" \
    --bind "${HOME}:${HOME}" \
    --bind "${CKPT_ROOT}:${CKPT_ROOT}" \
    --env "HF_HOME=$HF_HOME" \
    --env "PYTHONPATH=${PROJ}/src:${PY314_EXTRAS}" \
    --env "XDG_CACHE_HOME=$WORK/cache/xdg" \
    --env "VLLM_CACHE_ROOT=$WORK/cache/vllm" \
    --env "TRITON_CACHE_DIR=$WORK/cache/triton" \
    --env "TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor" \
    --env "FLASHINFER_WORKSPACE_BASE=$WORK/cache/flashinfer" \
    --env "VLLM_WORKER_MULTIPROC_METHOD=spawn" \
    --env "VLLM_NO_USAGE_STATS=1" \
    --env "TOKENIZERS_PARALLELISM=false" \
    --env "EASYEP_ATTN=auto" \
    --env "EASYEP_TRUST_REMOTE_CODE=1" \
    --env "EASYEP_VLLM_EXTRA=$EXTRA_JSON" \
    "$SIF" python3 -m easyep.generate "$@"
}

# ---- Standalone unpruned baseline modes (run concurrently with prep!) ----
if [ "${ONLY_BASE:-}" = "full" ]; then
  echo "================ BASELINE: FULL BF16 (70.1 GB GPU) ($(date)) ================"
  vllm_run "$VLLM_EXTRA_MTP" \
    --model "$MODEL" --benches "${BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
    --temperature 1.0 --top-p 0.95 --top-k 20 --gpu-mem 0.94 \
    --tag full --out-dir "$WORK/eval/full"
  exit 0
fi

if [ "${ONLY_BASE:-}" = "full_fp8" ]; then
  echo "================ BASELINE: OFFICIAL FP8 (37.9 GB GPU) ($(date)) ================"
  vllm_run "$VLLM_EXTRA_MTP" \
    --model "$MODEL_FP8" --benches "${BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
    --temperature 1.0 --top-p 0.95 --top-k 20 --gpu-mem 0.94 \
    --tag full_fp8 --out-dir "$WORK/eval/full_fp8"
  exit 0
fi

# ---- STAGE 1 & 2: SHARED PREP (calib + score + select + teacher KL cache) ----
TCACHE="$WORK/teacher/math__Qwen4-35B-A3B.pt"
if [ -z "${SKIP_PREP:-}" ]; then
  echo "================ STAGE 1: MATH CALIBRATION (25 AIME23) ($(date)) ================"
  [ -f "$WORK/calib/math/aime23.summary.json" ] || \
    vllm_run "$VLLM_EXTRA_MTP" \
      --model "$MODEL" --benches aime23 --limit 25 --n 1 --save-tokens --max-model-len "$MAXLEN" \
      --temperature 1.0 --top-p 0.95 --top-k 20 --gpu-mem 0.94 \
      --tag calib_math --out-dir "$WORK/calib/math"

  echo "================ STAGE 2: SCORE + SELECT ($(date)) ================"
  [ -f "$WORK/scores/math.npz" ] || \
    "$HF_PY" -m easyep.score --model "$MODEL" --calib "$WORK/calib/math/aime23.jsonl" \
      --max-len "$MAXLEN" --out "$WORK/scores/math.npz"

  for M in easyep gating frequency random; do
    for K in 128 96 64; do
      [ -f "$WORK/keep/math_${M}_k${K}.json" ] || \
        "$HF_PY" -m easyep.select --scores "$WORK/scores/math.npz" --method "$M" --keep "$K" \
          --out "$WORK/keep/math_${M}_k${K}.json"
    done
  done

  echo "================ STAGE 2b: BUILD SHARED TEACHER KL CACHE ($(date)) ================"
  if [ ! -f "$TCACHE" ]; then
    "$HF_PY" - "$MODEL" "$WORK/calib/math/aime23.jsonl" "$HEAL_MAXLEN" "$TCACHE" <<'PY'
import os, sys, time, torch
from pathlib import Path
from easyep import heal, score

model_id, calib, max_len, cache = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
t0 = time.time()
seqs = heal.load_sequences([calib], max_len, None)
dev = os.environ.get("HF_DEV", "auto")
teacher = score._load_model(model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map=dev)
teacher.eval().requires_grad_(False)
tgt = heal.teacher_targets(teacher, seqs)
cache.parent.mkdir(parents=True, exist_ok=True)
tmp = cache.with_name(f"{cache.name}.tmp{os.getpid()}")
torch.save(tgt, tmp)
os.replace(tmp, cache)
print(f"[prep] wrote teacher cache {cache} ({len(seqs)} seqs) in {time.time() - t0:.0f}s", flush=True)
PY
  fi
fi
[ -n "${ONLY_PREP:-}" ] && { echo "[qwen4] ONLY_PREP done $(date)"; exit 0; }

# ---- STAGE 3: COMPRESSED CONFIGS (sharded cleanly across parallel GPUs!) ----
_IDX=0
run_cfg() {
  # run_cfg <method|full> <keep|256> <quant:none|q3|g3> <heal:none|kl|sqat>
  _IDX=$((_IDX + 1))
  [ -n "${SHARD_N:-}" ] && [ $(( (_IDX - 1) % SHARD_N )) -ne "${SHARD_I:-0}" ] && return 0
  local METHOD=$1 KEEP=$2 QUANT=$3 HEAL=$4
  local TAG
  if [ "$METHOD" = "full" ]; then TAG="full"; else TAG="math_${METHOD}_k${KEEP}"; fi
  [ "$QUANT" = q3 ] && TAG="${TAG}_q3"
  [ "$QUANT" = g3 ] && TAG="${TAG}_g3-math-160k"
  [ "$HEAL" = kl ]   && TAG="${TAG}_heal-router-200"
  [ "$HEAL" = sqat ] && TAG="${TAG}_heal-router+scales-200"

  local MISSING=0
  for b in "${BENCHES[@]}"; do [ -f "$WORK/eval/$TAG/$b.summary.json" ] || MISSING=1; done
  [ "$MISSING" = 0 ] && { echo "[qwen4] $TAG done, skipping"; return 0; }

  echo "---- [qwen4] Building & evaluating $TAG ($(date)) ----"
  local CKPT="$CKPT_ROOT/$TAG"
  local CALIB="$WORK/calib/math/aime23.jsonl"
  local KFLAG=()
  [ "$METHOD" != "full" ] && KFLAG=(--keep "$WORK/keep/math_${METHOD}_k${KEEP}.json")
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  if [ "$QUANT" = g3 ]; then
    if [ "$METHOD" != "full" ]; then
      # Prune first into jobtmp (1 TB quota, 0 GB /dev/shm) so GPTQ loads only the kept experts
      # (22-38 GB instead of 71 GB -> 100% GPU-resident with zero meta/CPU offload on 96 GB Blackwells!).
      local PRUNED_TMP="${TMPDIR:-/jobtmp/${USER}}/easyep-q4-p-${SLURM_JOB_ID:-$$}-${TAG}"
      rm -rf "$PRUNED_TMP"
      "$HF_PY" -m easyep.prune --model "$MODEL" "${KFLAG[@]}" --out "$PRUNED_TMP"
      "$HF_PY" -m easyep.gptq --model "$PRUNED_TMP" --calib "$CALIB" \
        --bits 3 --max-tokens 160000 --max-len "$MAXLEN" --expert-chunk "$GPTQ_CHUNK" \
        --device "$HF_DEV" --out "$CKPT"
      cp "$PRUNED_TMP/easyep_keep.json" "$CKPT/"
      rm -rf "$PRUNED_TMP"
    else
      "$HF_PY" -m easyep.gptq --model "$MODEL" --calib "$CALIB" \
        --bits 3 --max-tokens 160000 --max-len "$MAXLEN" --expert-chunk "$GPTQ_CHUNK" \
        --device "$HF_DEV" --out "$CKPT"
    fi
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  elif [ "$QUANT" = q3 ]; then
    "$HF_PY" -m easyep.quant --model "$MODEL" "${KFLAG[@]}" --bits 3 --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  else
    "$HF_PY" -m easyep.prune --model "$MODEL" "${KFLAG[@]}" --out "$CKPT"
  fi

  local EVAL_CKPT="$CKPT"
  if [ "$HEAL" != "none" ]; then
    local TRAIN_GROUPS="router"
    local LR="1e-4"
    [ "$HEAL" = sqat ] && { TRAIN_GROUPS="router,scales"; LR="5e-5"; }
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --teacher-cache "$TCACHE" \
      --calib "$CALIB" --loss kl --train "$TRAIN_GROUPS" --steps 200 --lr "$LR" \
      --max-len "$HEAL_MAXLEN" --chunk "$HEAL_CHUNK" --device "$HF_DEV" --teacher-device "$HF_DEV" \
      --out "$CKPT.healed"
    cp "$CKPT.healed/easyep_heal.json" "$WORK/eval/$TAG/"
    EVAL_CKPT="$CKPT.healed"
  fi

  vllm_run "$VLLM_EXTRA_PRUNED" \
    --model "$EVAL_CKPT" --benches "${BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
    --temperature 1.0 --top-p 0.95 --top-k 20 --gpu-mem 0.94 \
    --tag "$TAG" --out-dir "$WORK/eval/$TAG"
  rm -rf "$CKPT" "$CKPT.healed"
}

# 10 compressed configs -> SHARD_N=10 launches ALL 10 simultaneously across 10 Blackwell GPUs!
# 0. HEADLINE (2x2 cell 1,1): EASY-EP 50% (k128) + 3-bit Domain GPTQ + Heal   [12.0 GB GPU, 5.8x BF16, 3.2x FP8]
run_cfg easyep 128 g3   kl
# 1. EASY-EP 50% (k128) BF16 + Heal                                           [37.9 GB GPU, exact size match to FP8]
run_cfg easyep 128 none kl
# 2. Aggressive: EASY-EP 62.5% (k96) + 3-bit Domain GPTQ + Heal               [10.4 GB GPU, 6.7x BF16, 3.6x FP8]
run_cfg easyep 96  g3   kl
# 3. Ultra-aggressive: EASY-EP 75% (k64) + 3-bit Domain GPTQ + Heal           [ 8.8 GB GPU, 8.0x BF16, 4.3x FP8]
run_cfg easyep 64  g3   kl
# 4. 2x2 cell (0,0): EASY-EP 50% (k128) + plain 3-bit RTN                     [12.0 GB GPU]
run_cfg easyep 128 q3   none
# 5. 2x2 cell (0,1): EASY-EP 50% (k128) + plain 3-bit RTN + Heal              [12.0 GB GPU]
run_cfg easyep 128 q3   kl
# 6. 2x2 cell (1,0): EASY-EP 50% (k128) + 3-bit Domain GPTQ (no heal)         [12.0 GB GPU]
run_cfg easyep 128 g3   none
# 7. EASY-EP 50% (k128) BF16 unhealed                                         [37.9 GB GPU, size-matched to FP8]
run_cfg easyep 128 none none
# 8. Router-healing control: Gating 50% (k128) + Heal                         [37.9 GB GPU]
run_cfg gating 128 none kl
# 9. Router-collapse control: Gating 50% (k128) unhealed                      [37.9 GB GPU]
run_cfg gating 128 none none

echo "[qwen4] SHARD ${SHARD_I:-all}/${SHARD_N:-1} DONE $(date)"
