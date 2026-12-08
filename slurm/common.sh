# Sourced by every job script. Paths on Oscar.
export PROJ=${PROJ:-$HOME/easyep}
export WORK=${WORK:-/oscar/scratch/$USER/easyep}
export HF_HOME=${HF_HOME:-/oscar/scratch/$USER/hf}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/oscar/scratch/$USER/uv-cache}
export MODEL=${MODEL:-Qwen/Qwen3-30B-A3B}
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
mkdir -p "$WORK"/{calib,scores,keep,ckpt,eval,logs}

# Twin jobs (submit.sh FORCE=both: one copy on condo, one on scavenger, same job name). Whichever starts first
# cancels the other while it is still pending. If both started at once, the higher job id steps aside.
if [ -n "${TWIN:-}" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
  _twins=$(squeue -h -u "$USER" --name="$SLURM_JOB_NAME" -o "%i %T" | awk -v me="$SLURM_JOB_ID" '$1 != me' || true)
  _pend=$(awk '$2 == "PENDING" {print $1}' <<< "$_twins")
  if [ -n "$_pend" ]; then echo "[common] twin: cancelling pending copy $_pend"; scancel $_pend || true; fi
  _older=$(awk -v me="$SLURM_JOB_ID" '$2 != "PENDING" && $1 + 0 < me + 0 {print $1}' <<< "$_twins")
  if [ -n "$_older" ]; then echo "[common] twin $_older already running; exiting"; exit 0; fi
fi

NGPU=${SLURM_GPUS_ON_NODE:-$( (nvidia-smi -L 2>/dev/null || true) | wc -l)}
export NGPU
cd "$PROJ"
echo "[common] host=$(hostname) gpus=$NGPU job=${SLURM_JOB_ID:-local} $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
# vLLM forks its EngineCore by default; if anything initialized the CUDA driver in the parent first, the forked
# child intermittently dies with "CUDA driver initialization failed". Spawn a fresh process instead.
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# Check the GPU before a multi-minute model load; retry briefly (a just-preempted GPU can still be tearing down),
# then requeue the job (scavenger jobs are submitted with --requeue) rather than fail.
if [ "$NGPU" -gt 0 ] && [ -x "$PROJ/.venv-vllm/bin/python" ]; then
  for _try in 1 2 3; do
    "$PROJ/.venv-vllm/bin/python" -c "import torch; torch.cuda.init(); print('[common] cuda ok', torch.cuda.device_count())" && break
    echo "[common] CUDA init failed on $(hostname) (try $_try, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
    [ "$_try" = 3 ] && { [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue "$SLURM_JOB_ID"; exit 3; }
    sleep 30
  done
fi

HF_PY="$PROJ/.venv/bin/python"          # transformers<5: scoring hooks
VLLM_PY="$PROJ/.venv-vllm/bin/python"   # vLLM: generation / evaluation
# Triton 3.7 compiles sm_100 (B200) kernels with a bundled CUDA-13.1 ptxas whose cubins the
# CUDA-12.9 driver can't load (segfault in cuModuleLoad). Use the CUDA-12.9 ptxas from the venv instead.
_PTXAS="$PROJ/.venv-vllm/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas"
if [ -x "$_PTXAS" ]; then export TRITON_PTXAS_PATH="$_PTXAS" TRITON_PTXAS_BLACKWELL_PATH="$_PTXAS"; fi
# FlashInfer would JIT-compile (needs nvcc+ninja, not on Oscar nodes); use the PyTorch sampler instead.
export VLLM_USE_FLASHINFER_SAMPLER=0

# map a domain to its calibration benchmark (keep in sync with easyep/data.py CALIBRATION)
calib_bench() { case "$1" in math) echo aime23;; science) echo gpqa_main_nodiamond;; medical) echo medqa_train;; code) echo lcb_v3;; esac; }
eval_benches() { case "$1" in math) echo "aime24 aime25 hmmt25";; math_broad) echo "math500 gsm8k";; science) echo gpqa_diamond;; medical) echo medqa_test;; code) echo "humaneval mbpp";; all) echo "aime24 aime25 hmmt25 gpqa_diamond medqa_test";; esac; }
