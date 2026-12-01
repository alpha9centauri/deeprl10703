#!/usr/bin/env bash
# CPU-only build of the separate training env. The generation env (handoff-rl) is
# not touched.
#
# torch is pinned to 2.10.0 for the same reason vllm was pinned in Week 1: this box
# runs driver 530.30.02 (CUDA 12.1), and torch >= 2.11 ships as CUDA 13 wheels that
# need driver >= 580. 2.10.0 is the newest CUDA 12 build (cuda-runtime-cu12 12.8.90),
# which the driver supports under CUDA 12.x minor version compatibility. torch is
# named in the same pip command as everything else so the resolver cannot quietly
# upgrade it while satisfying trl.
set -euo pipefail
CONDA=/data_new/vchandr2/miniconda3
ENVDIR=$CONDA/envs/handoff-rl-train
export HF_HOME=/data_new/vchandr2/handoff-rl/hf_cache

echo "=== $(date) creating env ==="
"$CONDA/bin/conda" create -y -n handoff-rl-train python=3.10
PY="$ENVDIR/bin/python"
echo "=== $(date) python: $($PY -V) ==="

echo "=== $(date) pip install ==="
"$PY" -m pip install --upgrade pip
"$PY" -m pip install "torch==2.10.0" trl peft accelerate transformers datasets \
    math-verify wandb

echo "=== $(date) key versions ==="
"$PY" -c "
import torch, trl, peft, accelerate, transformers
print('torch', torch.__version__, 'cuda', torch.version.cuda)
print('trl', trl.__version__); print('peft', peft.__version__)
print('accelerate', accelerate.__version__); print('transformers', transformers.__version__)
"
echo "=== $(date) SETUP DONE ==="
