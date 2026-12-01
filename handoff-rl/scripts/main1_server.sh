#!/usr/bin/env bash
# Start the frozen Qwen2.5-7B-Instruct as a vLLM server on GPU 0.
#
# --generation-config vllm is essential: the served path merges the model's
# generation_config.json (do_sample, temperature 0.7, top_p 0.8, top_k 20,
# repetition_penalty 1.1) into every request's defaults, unlike the offline LLM()
# path. Without this the server would silently not be greedy even when a request
# asks for temperature 0.
set -euo pipefail
ROOT=/data_new/vchandr2/handoff-rl
PY=/data_new/vchandr2/miniconda3/envs/handoff-rl/bin/python
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=$ROOT/hf_cache
exec "$PY" -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct \
    --served-model-name big \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.85 \
    --generation-config vllm \
    --host 127.0.0.1 --port 8077
