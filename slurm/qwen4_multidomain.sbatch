#!/bin/bash
# Parameterized multi-domain runner (Full vs. EASY-EP k=128 vs. Ours = 3-bit Domain GPTQ + Router Heal)
# for Qwen4-35B-A3B on Oscar native driver-615+ Blackwell GPUs (B200 & RTX Pro 6000).
# Each DOM (science|medical|code) is 100% file-disjoint and idempotent.
#
# Usage:
#   DOM=science GPUS="b200|maxq" FORCE=condo slurm/submit.sh -J q4-sci slurm/qwen4_multidomain.sbatch
#SBATCH -J q4-md
#SBATCH -c 12
#SBATCH --mem=180G
#SBATCH -t 08:00:00
#SBATCH -o /oscar/scratch/%u/easyep_qwen4/logs/%x-%j.out
set -euo pipefail

: "${DOM:?Set DOM=science|medical|code}"

export PROJ="${PROJ:-$HOME/easyep}"
export WORK="/oscar/scratch/${USER}/easyep_qwen4"
export HF_HOME="/oscar/scratch/${USER}/hf"
export MODEL="Qwen/Qwen4-35B-A3B"
export SIF="$WORK/vllm-qwen4.sif"
export HF_PY="$WORK/venv-hf/bin/python"
export PY314_EXTRAS="$WORK/py314-extras"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

MAXLEN="${MAXLEN:-32768}"
GPTQ_MAXLEN="${GPTQ_MAXLEN:-8192}"
HEAL_MAXLEN="${HEAL_MAXLEN:-8192}"
KEEP_K="${KEEP_K:-128}"
BITS="${BITS:-3}"
SKIP_EP="${SKIP_EP:-0}"

case "$DOM" in
  math)
    CALIB_BENCH="aime23"
    CALIB_LIMIT=25
    EVAL_BENCHES=(aime24 aime25 hmmt25)
    N_EVAL="${N_EVAL:-8}"
    EVAL_TEMP=1.0
    ;;
  science)
    CALIB_BENCH="gpqa_main_nodiamond"
    CALIB_LIMIT=25
    EVAL_BENCHES=(gpqa_diamond)
    N_EVAL=4
    EVAL_TEMP=1.0
    ;;
  medical)
    CALIB_BENCH="medqa_train"
    CALIB_LIMIT=100
    EVAL_BENCHES=(medqa_test)
    N_EVAL=1
    EVAL_TEMP=1.0
    ;;
  code)
    CALIB_BENCH="lcb_v3"
    CALIB_LIMIT=25
    EVAL_BENCHES=(humaneval mbpp)
    N_EVAL=1
    EVAL_TEMP=0.2
    ;;
  *)
    echo "Unknown DOM=$DOM" >&2; exit 1
    ;;
esac

mkdir -p "$WORK"/{calib/"$DOM",scores,keep,eval,teacher,logs,cache/{xdg,vllm,triton,triton_hf,inductor,inductor_hf,flashinfer}}

_SHM_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)
if [ -n "${CKPT_USE_TMPDIR:-}" ] && [ -n "${TMPDIR:-}" ]; then
  CKPT_ROOT="$TMPDIR/easyep-qwen4-${DOM}-${SLURM_JOB_ID:-$$}"
elif [ "${_SHM_GB:-0}" -ge 120 ]; then
  CKPT_ROOT="/dev/shm/easyep-qwen4-${DOM}-${SLURM_JOB_ID:-$$}"
elif [ -n "${TMPDIR:-}" ]; then
  CKPT_ROOT="$TMPDIR/easyep-qwen4-${DOM}-${SLURM_JOB_ID:-$$}"
else
  CKPT_ROOT="/dev/shm/easyep-qwen4-${DOM}-${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${GPU_MEM_MB:-0}" -ge 140000 ]; then
  HF_DEV="${HF_DEV:-cuda}"
  GPTQ_CHUNK="${GPTQ_CHUNK:-128}"
  HEAL_CHUNK="${HEAL_CHUNK:-4096}"
else
  HF_DEV="${HF_DEV:-auto}"
  GPTQ_CHUNK="${GPTQ_CHUNK:-32}"
  HEAL_CHUNK="${HEAL_CHUNK:-2048}"
fi
export HF_DEV

echo "[qwen4-md] host=$(hostname) job=${SLURM_JOB_ID:-local} DOM=$DOM K=$KEEP_K N_EVAL=$N_EVAL GPU_MEM=${GPU_MEM_MB}MiB HF_DEV=$HF_DEV $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

unset TRITON_PTXAS_PATH TRITON_PTXAS_BLACKWELL_PATH VLLM_USE_FLASHINFER_SAMPLER LD_LIBRARY_PATH || true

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

CALIB_JSONL="$WORK/calib/${DOM}/${CALIB_BENCH}.jsonl"
KEEP_JSON="$WORK/keep/${DOM}_easyep_k${KEEP_K}.json"
TCACHE="$WORK/teacher/${DOM}__Qwen4-35B-A3B.pt"

if [ "${ONLY_FP8:-}" = "1" ]; then
  MODEL_FP8="Qwen/Qwen4-35B-A3B-FP8"
  MISSING_FP8=0
  for b in "${EVAL_BENCHES[@]}"; do [ -f "$WORK/eval/full_fp8/${b}.summary.json" ] || MISSING_FP8=1; done
  if [ "$MISSING_FP8" = 1 ]; then
    echo "==== OFFICIAL FP8 ($MODEL_FP8) on (${EVAL_BENCHES[*]}) (N=$N_EVAL T=$EVAL_TEMP) ($(date)) ===="
    vllm_run "$VLLM_EXTRA_MTP" \
      --model "$MODEL_FP8" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
      --temperature "$EVAL_TEMP" --top-p 0.95 --top-k 20 --gpu-mem 0.94 \
      --tag full_fp8 --out-dir "$WORK/eval/full_fp8"
  else
    echo "[qwen4-md] full_fp8 (${EVAL_BENCHES[*]}) already done, skipping"
  fi
  echo "[qwen4-md] FP8 DOM=$DOM DONE $(date)"
  exit 0
fi

# 1. Calib generation + Full baseline
if [ ! -f "$CALIB_JSONL" ]; then
  echo "==== [1/5] CALIBRATION: $CALIB_BENCH (limit=$CALIB_LIMIT) ($(date)) ===="
  vllm_run "$VLLM_EXTRA_MTP" \
    --model "$MODEL" --benches "$CALIB_BENCH" --limit "$CALIB_LIMIT" --n 1 --save-tokens \
    --max-model-len "$MAXLEN" --temperature "$EVAL_TEMP" --top-p 0.95 --top-k 20 --gpu-mem 0.94 \
    --tag "calib_${DOM}" --out-dir "$WORK/calib/${DOM}"
fi

MISSING_FULL=0
for b in "${EVAL_BENCHES[@]}"; do [ -f "$WORK/eval/full/${b}.summary.json" ] || MISSING_FULL=1; done
if [ "$MISSING_FULL" = 1 ]; then
  echo "==== [2/5] FULL BASELINE on (${EVAL_BENCHES[*]}) ($(date)) ===="
  vllm_run "$VLLM_EXTRA_MTP" \
    --model "$MODEL" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
    --temperature "$EVAL_TEMP" --top-p 0.95 --top-k 20 --gpu-mem 0.94 \
    --tag full --out-dir "$WORK/eval/full"
fi

# 2. Score + Select + Teacher cache
if [ ! -f "$WORK/scores/${DOM}.npz" ]; then
  echo "==== [3/5] SCORE + SELECT ($(date)) ===="
  "$HF_PY" -m easyep.score --model "$MODEL" --calib "$CALIB_JSONL" \
    --max-len "$MAXLEN" --out "$WORK/scores/${DOM}.npz"
fi
if [ ! -f "$KEEP_JSON" ]; then
  "$HF_PY" -m easyep.select --scores "$WORK/scores/${DOM}.npz" --method easyep --keep "$KEEP_K" --out "$KEEP_JSON"
fi

if [ ! -f "$TCACHE" ]; then
  echo "==== [3b/5] BUILD TEACHER KL CACHE ($(date)) ===="
  "$HF_PY" - "$MODEL" "$CALIB_JSONL" "$HEAL_MAXLEN" "$TCACHE" <<'PY'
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

# 3. EASY-EP bf16 (skippable via SKIP_EP=1)
TAG_EP="${DOM}_easyep_k${KEEP_K}"
if [ "$SKIP_EP" != "1" ]; then
  MISSING_EP=0
  for b in "${EVAL_BENCHES[@]}"; do [ -f "$WORK/eval/$TAG_EP/${b}.summary.json" ] || MISSING_EP=1; done
  if [ "$MISSING_EP" = 1 ]; then
    echo "==== [4/5] EASY-EP bf16: $TAG_EP ($(date)) ===="
    CKPT="$CKPT_ROOT/$TAG_EP"
    rm -rf "$CKPT"
    mkdir -p "$WORK/eval/$TAG_EP"
    "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$CKPT"
    vllm_run "$VLLM_EXTRA_PRUNED" \
      --model "$CKPT" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
      --temperature "$EVAL_TEMP" --top-p 0.95 --top-k 20 --gpu-mem 0.94 \
      --tag "$TAG_EP" --out-dir "$WORK/eval/$TAG_EP"
    rm -rf "$CKPT"
  fi
fi

# 4. Ours: EASY-EP k=KEEP_K + BITS-bit Domain GPTQ + 200-step KL Router Heal
TAG_OURS="${DOM}_easyep_k${KEEP_K}_g${BITS}-${DOM}-160k_heal-router-200"
MISSING_OURS=0
for b in "${EVAL_BENCHES[@]}"; do [ -f "$WORK/eval/$TAG_OURS/${b}.summary.json" ] || MISSING_OURS=1; done
if [ "$MISSING_OURS" = 1 ]; then
  echo "==== [5/5] OURS (${BITS}-bit GPTQ + Router Heal): $TAG_OURS ($(date)) ===="
  CKPT="$CKPT_ROOT/$TAG_OURS"
  PRUNED_TMP="${TMPDIR:-/jobtmp/${USER}}/easyep-q4-p-${SLURM_JOB_ID:-$$}-${TAG_OURS}"
  rm -rf "$CKPT" "$CKPT.healed" "$PRUNED_TMP"
  mkdir -p "$WORK/eval/$TAG_OURS"
  "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP_JSON" --out "$PRUNED_TMP"
  "$HF_PY" -m easyep.gptq --model "$PRUNED_TMP" --calib "$CALIB_JSONL" \
    --bits "$BITS" --max-tokens 160000 --max-len "$GPTQ_MAXLEN" --expert-chunk "$GPTQ_CHUNK" \
    --device "$HF_DEV" --out "$CKPT"
  cp "$PRUNED_TMP/easyep_keep.json" "$CKPT/"
  rm -rf "$PRUNED_TMP"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG_OURS/"
  "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --teacher-cache "$TCACHE" \
    --calib "$CALIB_JSONL" --loss kl --train router --steps 200 --lr 1e-4 \
    --max-len "$HEAL_MAXLEN" --chunk "$HEAL_CHUNK" --device "$HF_DEV" --teacher-device "$HF_DEV" \
    --out "$CKPT.healed"
  cp "$CKPT.healed/easyep_heal.json" "$WORK/eval/$TAG_OURS/"
  vllm_run "$VLLM_EXTRA_PRUNED" \
    --model "$CKPT.healed" --benches "${EVAL_BENCHES[@]}" --n "$N_EVAL" --max-model-len "$MAXLEN" \
    --temperature "$EVAL_TEMP" --top-p 0.95 --top-k 20 --gpu-mem 0.94 \
    --tag "$TAG_OURS" --out-dir "$WORK/eval/$TAG_OURS"
  rm -rf "$CKPT" "$CKPT.healed"
fi

echo "==== [qwen4-md] COMPLETE DOM=$DOM ($(date)) ===="
