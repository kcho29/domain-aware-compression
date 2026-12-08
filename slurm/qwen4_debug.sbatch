#!/bin/bash
# End-to-end debug validation of the entire Qwen4-35B-A3B compression pipeline on 1x B200 (~10-15 min):
#   0. Verify container py314 overlay (datasets + math_verify) and HF/vLLM caches
#   1. Generate 2 AIME24 problems on BF16 (with MTP) & official FP8 (with MTP) -> inspect raw outputs + grading
#   2. Generate 2 AIME23 calibration demos (--save-tokens)
#   3. Score (easyep.score) -> Select (k128 easyep) -> Prune (easyep.prune)
#   4. Domain GPTQ 3-bit (--expert-chunk 128) -> KL Router Healing (10 steps, --chunk 4096)
#   5. Serve the pruned+GPTQ+healed Qwen4 checkpoint in vLLM-qwen4.sif on 2 AIME24 problems!
#
# Launch on a native CUDA-13.4 B200 (driver 615.71.10):
#   GPUS=b200 FORCE=condo slurm/submit.sh slurm/qwen4_debug.sbatch
#SBATCH -J qwen4-debug
#SBATCH -c 16
#SBATCH --mem=240G
#SBATCH -t 01:30:00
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

mkdir -p "$WORK"/{debug,logs,cache/{xdg,vllm,triton,inductor,flashinfer}}
DBG="$WORK/debug"
rm -rf "$DBG"
mkdir -p "$DBG"/{calib,scores,keep,eval_bf16,eval_fp8,eval_compressed}

# Pick fast checkpoint dir with >= 160 GB free (prefer /dev/shm on 2TB-RAM B200, else $TMPDIR jobtmp)
_SHM_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)
if [ "${_SHM_GB:-0}" -ge 160 ]; then
  CKPT_ROOT="/dev/shm/easyep-qwen4-dbg-${SLURM_JOB_ID:-$$}"
elif [ -n "${TMPDIR:-}" ]; then
  CKPT_ROOT="$TMPDIR/easyep-qwen4-dbg-${SLURM_JOB_ID:-$$}"
else
  CKPT_ROOT="/dev/shm/easyep-qwen4-dbg-${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

echo "[qwen4-debug] host=$(hostname) job=${SLURM_JOB_ID:-local} CKPT_ROOT=$CKPT_ROOT $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# Unset host CUDA-12.9 overrides so vllm-qwen4.sif uses its native CUDA-13.2 toolchain on driver 615+
unset TRITON_PTXAS_PATH TRITON_PTXAS_BLACKWELL_PATH VLLM_USE_FLASHINFER_SAMPLER LD_LIBRARY_PATH || true

vllm_run() {
  # Args: <vllm_extra_json> <args to easyep.generate...>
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
    --env "TOKENIZERS_PARALLELISM=false" \
    --env "EASYEP_ATTN=auto" \
    --env "EASYEP_TRUST_REMOTE_CODE=1" \
    --env "EASYEP_VLLM_EXTRA=$EXTRA_JSON" \
    "$SIF" python3 -m easyep.generate "$@"
}

# Base vLLM kwargs for Qwen4 on B200 (native NVFP4 KV cache + FP8 QSA indexer + text-only)
VLLM_EXTRA_PRUNED='{"language_model_only": true, "kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}}'
VLLM_EXTRA_MTP='{"language_model_only": true, "kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}, "speculative_config": {"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": true}}'

echo "================ STEP 0: VERIFY CONTAINER PY314 IMPORTS ($(date)) ================"
apptainer exec --nv \
  --bind "/oscar/scratch/${USER}:/oscar/scratch/${USER}" \
  --bind "${HOME}:${HOME}" \
  --env "PYTHONPATH=${PROJ}/src:${PY314_EXTRAS}" \
  "$SIF" python3 -c "import torch, vllm, datasets, math_verify, easyep; print('OK:', torch.__version__, vllm.__version__, torch.cuda.get_device_name(0))"

echo "================ STEP 1: DEBUG GEN BF16 + FP8 (2 AIME24, n=2) ($(date)) ================"
vllm_run "$VLLM_EXTRA_MTP" \
  --model "$MODEL" --benches aime24 --limit 2 --n 2 --max-model-len 16384 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --gpu-mem 0.92 \
  --tag dbg_full --out-dir "$DBG/eval_bf16" --overwrite

vllm_run "$VLLM_EXTRA_MTP" \
  --model "$MODEL_FP8" --benches aime24 --limit 2 --n 2 --max-model-len 16384 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --gpu-mem 0.92 \
  --tag dbg_fp8 --out-dir "$DBG/eval_fp8" --overwrite

echo "================ STEP 2: DEBUG CALIB (4 AIME23, n=1, --save-tokens) ($(date)) ================"
vllm_run "$VLLM_EXTRA_MTP" \
  --model "$MODEL" --benches aime23 --limit 4 --n 1 --save-tokens --max-model-len 16384 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --gpu-mem 0.92 \
  --tag dbg_calib --out-dir "$DBG/calib" --overwrite

echo "================ STEP 3: SCORE + SELECT (k128) ($(date)) ================"
"$HF_PY" -m easyep.score --model "$MODEL" --calib "$DBG/calib/aime23.jsonl" --max-len 8192 --out "$DBG/scores/math.npz"
"$HF_PY" -m easyep.select --scores "$DBG/scores/math.npz" --method easyep --keep 128 --out "$DBG/keep/math_easyep_k128.json"

echo "================ STEP 4: DOMAIN GPTQ 3-BIT (k128, --expert-chunk 128) ($(date)) ================"
"$HF_PY" -m easyep.gptq --model "$MODEL" --keep "$DBG/keep/math_easyep_k128.json" \
  --calib "$DBG/calib/aime23.jsonl" --bits 3 --max-tokens 16000 --max-len 4096 \
  --expert-chunk 128 --device cuda --out "$CKPT_ROOT/k128_g3"

echo "================ STEP 5: KL ROUTER HEALING (10 steps, --chunk 4096) ($(date)) ================"
"$HF_PY" -m easyep.heal --student "$CKPT_ROOT/k128_g3" --teacher "$MODEL" \
  --calib "$DBG/calib/aime23.jsonl" --teacher-cache "$DBG/teacher.pt" \
  --loss kl --train router --steps 10 --lr 1e-4 --warmup 2 --max-len 4096 \
  --val-frac 0.25 --eval-every 5 --chunk 4096 --device cuda --teacher-device cuda \
  --out "$CKPT_ROOT/k128_g3_healed"

echo "================ STEP 6: SERVE PRUNED+GPTQ+HEALED CKPT IN VLLM ($(date)) ================"
vllm_run "$VLLM_EXTRA_PRUNED" \
  --model "$CKPT_ROOT/k128_g3_healed" --benches aime24 --limit 2 --n 2 --max-model-len 16384 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --gpu-mem 0.92 \
  --tag dbg_k128_g3_healed --out-dir "$DBG/eval_compressed" --overwrite

echo "================ DEBUG VALIDATION SUMMARY ($(date)) ================"
"$HF_PY" - "$DBG" <<'PY'
import json, sys
from pathlib import Path
dbg = Path(sys.argv[1])
for name in ("eval_bf16", "eval_fp8", "eval_compressed"):
    s = json.load(open(dbg / name / "aime24.summary.json"))
    rows = [json.loads(l) for l in open(dbg / name / "aime24.jsonl")]
    print(f"--- {name}: pass@1={s['pass@1']:.1f}% mean_tok={s['mean_tokens']:.0f} tok/s={s['batch_output_tok_per_s']:.0f} ---")
    for r in rows[:2]:
        txt = r["outputs"][0]
        print(f"  {r['id']} gold={r['answer']} correct={r['correct']} has_</think>={'</think>' in txt} tail={txt[-140:]!r}")
PY
echo "[qwen4-debug] ALL 6 STAGES PASSED $(date)"
