#!/usr/bin/env bash
# CPU-only environment build for handoff-rl. No GPU is touched here.
#
# vllm is pinned to 0.19.1 deliberately. This box runs driver 530.30.02 (CUDA 12.1).
# vllm >= 0.20 pins torch >= 2.11, whose wheels are CUDA 13 builds and need driver
# >= 580, so they cannot run here. 0.19.1 is the newest release that still pins a
# CUDA 12 torch (2.10.0, cuda-runtime-cu12 12.8.90), which this driver supports under
# CUDA 12.x minor version compatibility (driver >= 525.60.13).
set -euo pipefail
CONDA=/data_new/vchandr2/miniconda3
ENVDIR=$CONDA/envs/handoff-rl
export HF_HOME=/data_new/vchandr2/handoff-rl/hf_cache

echo "=== $(date) creating env ==="
"$CONDA/bin/conda" create -y -n handoff-rl python=3.10

PY="$ENVDIR/bin/python"
echo "=== $(date) python: $($PY -V) ==="

echo "=== $(date) pip install ==="
"$PY" -m pip install --upgrade pip
"$PY" -m pip install "vllm==0.19.1" transformers datasets math-verify pandas matplotlib wandb

echo "=== $(date) key versions ==="
"$PY" -c "import torch, vllm, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('vllm', vllm.__version__); print('transformers', transformers.__version__)"
echo "=== $(date) SETUP DONE ==="
