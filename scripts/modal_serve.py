"""Live vLLM endpoints on Modal: the three model workers the gateway routes to.

    modal deploy scripts/modal_serve.py

Deploy prints one URL per class, each speaking the OpenAI protocol. `model` in the
request body is the short key, not the Hugging Face id. Decoding settings, model ids
and the vllm version come from common.py, so a demo cannot drift from the batch
measurements, but four things are the caller's: temperature and max_tokens are
per-request, so send REQUEST_DEFAULTS; the server applies the chat template, so do
not apply it twice; a cold container answers 503 without queueing, so retry; and
usage.completion_tokens is the cost axis, so record it.

Numbers for the report come from modal_gen.py. This path is for the gateway and the
demo, and the two never share a table.
"""
import subprocess
import sys
from pathlib import Path

import modal

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, "/root")        # where the image puts common.py, in the container
from common import (
    GPU_MEM_UTIL,
    MAX_MODEL_LEN,
    MAX_TOKENS,
    MODAL_GPUS,
    MODELS,
    TEMPERATURE,
    TRANSFORMERS_VERSION,
    VLLM_VERSION,
)

PORT = 8000
# a weight load plus an engine init, 109 s for the 1.5B; Modal defaults to 30 s
STARTUP_TIMEOUT = 15 * 60
SCALEDOWN_WINDOW = 5 * 60
# 1 keeps a container hot and bills while idle: a demo may want it, a batch run never
MIN_CONTAINERS = 0
# vllm batches concurrently itself, so prefer one busy container over many
TARGET_CONCURRENCY = 32
UNAUTHENTICATED = False

# What a caller must send for a response to be comparable to the batch runs.
REQUEST_DEFAULTS = {"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS}

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(SCRIPTS / "common.py"), "/root/common.py")
)

# shared with modal_gen.py, so weights download once and the compile cache persists
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache}

app = modal.App("handoff-rl-serve")

SERVER = dict(image=image, port=PORT, volumes=VOLUMES,
              startup_timeout=STARTUP_TIMEOUT, scaledown_window=SCALEDOWN_WINDOW,
              min_containers=MIN_CONTAINERS, target_concurrency=TARGET_CONCURRENCY,
              unauthenticated=UNAUTHENTICATED)


def serve(model_key):
    """Start vllm serve with modal_gen.py's decoding settings, so the two agree."""
    return subprocess.Popen([
        "vllm", "serve", MODELS[model_key],
        "--served-model-name", model_key,
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", str(GPU_MEM_UTIL),
        # without this the checkpoint's own repetition_penalty survives temperature 0
        "--generation-config", "vllm",
        # gateway_workers.py pins bfloat16 locally, so match it
        "--dtype", "bfloat16",
        "--host", "0.0.0.0", "--port", str(PORT),
    ])


# One class per model because gpu= is fixed at decoration time. The class names end
# up in the URLs, so they are the worker keys the gateway is given.
@app.server(gpu=MODAL_GPUS["small"], **SERVER)
class Small:
    @modal.enter()
    def start(self):
        self.proc = serve("small")

    @modal.exit()
    def stop(self):
        self.proc.terminate()


@app.server(gpu=MODAL_GPUS["medium"], **SERVER)
class Medium:
    @modal.enter()
    def start(self):
        self.proc = serve("medium")

    @modal.exit()
    def stop(self):
        self.proc.terminate()


@app.server(gpu=MODAL_GPUS["large"], **SERVER)
class Large:
    @modal.enter()
    def start(self):
        self.proc = serve("large")

    @modal.exit()
    def stop(self):
        self.proc.terminate()


# Printed by `modal deploy`; collected here so --worker-url has something to copy.
WORKSPACE = "cadyh"
REGION = "us-east"
WORKER_URLS = {k: f"https://{WORKSPACE}--{app.name}-{k}.{REGION}.modal.direct"
               for k in MODAL_GPUS}
