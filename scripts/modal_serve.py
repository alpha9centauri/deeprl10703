"""Live vLLM endpoints on Modal: the three model workers the gateway routes to.

Deliberately separate from modal_gen.py, and measured to be so. gsm8k-train-04730
sent to this path and run through the batch path gives the same 103-token prompt,
the same model, temperature 0, and the same correct answer (161) -- in 425
completion tokens here against 443 there. The cause is not established: both
predate the --generation-config fix below, and offline LLM() and vllm serve may
apply a model's sampling defaults differently, so batch composition is one candidate
among several. Both want re-measuring now that the sampling path is pinned.
Numbers for the report come from modal_gen.py, which batches a fixed split in a
fixed order. This path is for the gateway and the demo, and the two must never share
a table.

Both paths read their vllm version, model ids and decoding settings from common.py,
so a demo cannot silently drift from the measurements.

    modal deploy scripts/modal_serve.py

Deploy prints one URL per class. Each speaks the OpenAI protocol:

    POST <url>/v1/chat/completions
    {"model": "small", "messages": [...], "temperature": 0, "max_tokens": 2048}

`model` is the short key -- "small", "medium" or "large" -- not the Hugging Face id.
Each server answers to its own key only; routing between them is the gateway's job,
and which URL it posted to is the record of which model ran.

Four things the gateway has to get right. None of them can be enforced here:

  * Send REQUEST_DEFAULTS on every request. Serving takes temperature and
    max_tokens per request, so a gateway that omits them gets vllm's defaults, not
    this project's, and the results stop being comparable to anything.
  * Build the user message with common.user_message(question), which appends the
    fixed INSTRUCTION. The server applies the chat template; do not apply it in the
    gateway or it will be applied twice.
  * Treat HTTP 503 as "no container warm yet", not as failure. Modal servers do not
    queue requests the way functions queue inputs. Retry with backoff, or poll
    /health first. A cold start here is a weight load plus a vllm engine init,
    which measured 109 s for the 1.5B.
  * Record usage.completion_tokens from every response. Tokens are the project's
    cost axis. Latency is not, and a fast routing decision in front of a cold
    container is not a cheap system.

Auth is on, so these URLs do not let a stranger spend the project's credits. The
caller sends a Modal proxy-auth token; `modal token new` then the token id/secret
as Modal-Key / Modal-Secret headers. Flip UNAUTHENTICATED only for a throwaway
demo, and redeploy afterwards.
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
# A cold boot is a weight load plus an engine init; the 1.5B's init alone measured
# 109 s, and the 7B downloads ~15 GB the first time. Modal's default is 30 s.
STARTUP_TIMEOUT = 15 * 60
# Long enough that an interactive session does not pay a cold start between
# requests, short enough that a forgotten deployment does not bill all night.
SCALEDOWN_WINDOW = 5 * 60
# 1 keeps a container hot and bills while idle. Worth it for a live demo, never for
# a batch run -- that is what modal_gen.py is for.
MIN_CONTAINERS = 0
# vllm batches concurrent requests itself, so let one container take many rather
# than having Modal start a container per request.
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

# Shared with modal_gen.py, so a model's weights are downloaded once for both paths
# and vllm's compilation cache survives a cold start.
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache}

app = modal.App("handoff-rl-serve")

SERVER = dict(image=image, port=PORT, volumes=VOLUMES,
              startup_timeout=STARTUP_TIMEOUT, scaledown_window=SCALEDOWN_WINDOW,
              min_containers=MIN_CONTAINERS, target_concurrency=TARGET_CONCURRENCY,
              unauthenticated=UNAUTHENTICATED)


def serve(model_key):
    """Start vllm serve with modal_gen.py's decoding settings, so the two agree.

    max_model_len and gpu_memory_utilization are fixed here; temperature and
    max_tokens cannot be, because serving takes them per request. That asymmetry is
    why REQUEST_DEFAULTS exists and why the gateway has to send it.
    """
    return subprocess.Popen([
        "vllm", "serve", MODELS[model_key],
        "--served-model-name", model_key,
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", str(GPU_MEM_UTIL),
        # see modal_gen.py: without this the model's own sampling defaults apply,
        # and its repetition_penalty survives temperature 0
        "--generation-config", "vllm",
        # gateway_workers.py pins dtype="bfloat16" locally; match it rather than
        # inheriting whatever the checkpoint happens to declare
        "--dtype", "bfloat16",
        "--host", "0.0.0.0", "--port", str(PORT),
    ])


# One class per model because gpu= is fixed at decoration time. The class name ends
# up in the URL, so these are the names the gateway will be configured with.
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


# Modal names a Server's URL from the workspace, the app and the class, and the
# class names are the worker keys. Printed by `modal deploy`; collected here so
# run_gateway.py --worker-url has something to copy and the README can cite it.
WORKSPACE = "cadyh"
REGION = "us-east"
WORKER_URLS = {k: f"https://{WORKSPACE}--{app.name}-{k}.{REGION}.modal.direct"
               for k in MODAL_GPUS}
