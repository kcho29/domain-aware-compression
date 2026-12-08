#!/bin/bash
# One-time environment setup. Run on the Oscar login node:  bash slurm/setup_env.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"

# 1) HF-transformers env for scoring (pinned transformers<5 via pyproject)
rm -rf .venv
uv sync --python 3.11

# 2) vLLM env for generation/eval (vLLM pins its own torch/transformers)
# Oscar's driver supports CUDA <= 12.9; vLLM >= 0.33 ships CUDA-13-only wheels, so pin 0.32.0+cu129.
VLLM_VERSION=${VLLM_VERSION:-0.32.0}
rm -rf .venv-vllm
uv venv --python 3.12 .venv-vllm
VIRTUAL_ENV=$PROJ/.venv-vllm uv pip install "vllm==${VLLM_VERSION}+cu129" math-verify "datasets>=3" pandas huggingface_hub \
  --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/cu129" \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match
VIRTUAL_ENV=$PROJ/.venv-vllm uv pip install --no-deps -e .
# torchcodec's PyPI wheel links libnvrtc.so.13 (CUDA 13) and breaks `from vllm import LLM`; text-only, so drop it.
VIRTUAL_ENV=$PROJ/.venv-vllm uv pip uninstall torchcodec || true
.venv-vllm/bin/python -c "from vllm import LLM, SamplingParams"

.venv/bin/python -c "import transformers, torch; print('hf env', transformers.__version__, torch.__version__, torch.version.cuda)"
.venv-vllm/bin/python -c "import vllm, torch, transformers; print('vllm env', vllm.__version__, torch.__version__, torch.version.cuda, transformers.__version__)"
