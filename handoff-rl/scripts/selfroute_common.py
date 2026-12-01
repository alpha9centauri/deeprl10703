"""Shared pieces for the prompted self-routing baseline (Week 5 test split).

Separate from scripts/common.py so that nothing here can change the Week 1 or
Week 2 generation path.

SAMPLING. Every LLM built here passes generation_config="vllm", which makes vLLM
ignore the model's shipped generation_config.json. Qwen2.5-Instruct ships
do_sample with temperature 0.7, top_p 0.8, top_k 20 and repetition_penalty 1.1,
and vLLM's default generation_config="auto" reads that file. The offline LLM()
path only applies those defaults when sampling_params is None -- which is why the
Week 1 and Week 2 runs on this box were unaffected -- but the served path merges
them into every request. Pinning "vllm" here removes the footgun entirely rather
than relying on that distinction holding.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits_week5"
RAW = ROOT / "results" / "raw"
SCORED = ROOT / "results" / "scored"
TABLES = ROOT / "tables"

SMALL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BIG_MODEL = "Qwen/Qwen2.5-7B-Instruct"

TEMPERATURE = 0.0
MAX_TOKENS = 2048
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

SYSTEM_A = ("Before solving, decide whether you can solve this reliably. If yes, "
            "write SOLVE and then solve it. If not, write only HANDOFF and stop; "
            "a stronger model will solve it.")
SYSTEM_B = ("Solve step by step. If at any point you are not confident you can "
            "finish correctly, write HANDOFF and stop; a stronger model will "
            "continue from exactly where you stopped.")

SPLIT_FILE = {"gsm8k": "gsm8k_test.jsonl", "math": "math_test.jsonl"}


def guard_gpu():
    """Refuse unless exactly one GPU is visible and it is the intended one.

    HANDOFF_GPU names the physical card (default "1"). Both cards belong to this
    user as of 2026-11-17, and the self-routing chain runs on whichever frees
    first, so the id is a parameter rather than hard-coded.
    """
    want = os.environ.get("HANDOFF_GPU", "1")
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != want:
        raise SystemExit(
            f"refusing to run: CUDA_VISIBLE_DEVICES={cvd!r}, must be {want!r}")
    import torch
    n = torch.cuda.device_count()
    if n != 1:
        raise SystemExit(f"refusing to run: {n} visible CUDA devices, must be exactly 1")
    print(f"[GPU] CUDA_VISIBLE_DEVICES={cvd}, visible={n}, "
          f"name={torch.cuda.get_device_name(0)}", flush=True)


def build_llm(model_id, **kw):
    from vllm import LLM
    return LLM(model=model_id, max_model_len=MAX_MODEL_LEN,
               gpu_memory_utilization=GPU_MEM_UTIL,
               generation_config="vllm",   # ignore the model's sampling defaults
               **kw)


def log_sampling_params(sp, llm=None):
    """Print the effective sampling params for the first request of a run."""
    fields = ["temperature", "top_p", "top_k", "min_p", "repetition_penalty",
              "presence_penalty", "frequency_penalty", "max_tokens", "n", "seed"]
    vals = {f: getattr(sp, f, None) for f in fields}
    print(f"[SAMPLING] effective SamplingParams for the first request: {vals}",
          flush=True)
    greedy = (vals["temperature"] == 0.0 and vals["repetition_penalty"] == 1.0
              and vals["top_p"] == 1.0 and vals["top_k"] in (0, -1))
    print(f"[SAMPLING] greedy = {greedy}", flush=True)
    if llm is not None:
        try:
            d = llm.llm_engine.model_config.get_diff_sampling_param()
            print(f"[SAMPLING] model generation_config.json overrides vLLM would "
                  f"have applied: {d if d else '{} (none -- pinned to vllm)'}",
                  flush=True)
        except Exception as e:
            print(f"[SAMPLING] could not read model defaults: {type(e).__name__}",
                  flush=True)
    if not greedy:
        raise SystemExit("refusing to run: sampling is not greedy")


def user_message(question):
    return f"{question}\n{INSTRUCTION}"


def chat_prefix(tokenizer, question, system=None):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user_message(question)})
    return tokenizer.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=True)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    return path
