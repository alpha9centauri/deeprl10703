"""Shared pieces for main method part 1 (warm-up + GRPO pilot).

Separate from the Week 1/2 modules so nothing here can change those paths.
Sampling is pinned everywhere: generation_config="vllm" offline, and explicit
sampling parameters on every server request.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits_week5"
RAW = ROOT / "results" / "raw"
SCORED = ROOT / "results" / "scored"
TABLES = ROOT / "tables"
RUNS = ROOT / "runs" / "main1"

SMALL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BIG_MODEL = "Qwen/Qwen2.5-7B-Instruct"

TEMPERATURE = 0.0
MAX_TOKENS = 2048
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
MARKER = "<HANDOFF>"

SERVER_HOST, SERVER_PORT = "127.0.0.1", 8077
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"

# seeds, fixed in PREREG_main1.md
SEED_WARMUP_SUBSET = 40201
SEED_WARMUP_HOLDOUT = 40202
SEED_DEV_EVAL = 40203
SEED_GRPO_PROMPTS = 40204

C_BIG_SMALL, C_BIG_BIG = 1.0, 5.0
CUTS = (25, 50, 75)
SPLIT_FILE = {"gsm8k": "gsm8k_{}.jsonl", "math": "math_{}.jsonl"}


def guard_gpu(want_env="HANDOFF_GPU", default="1"):
    want = os.environ.get(want_env, default)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != want:
        raise SystemExit(f"refusing to run: CUDA_VISIBLE_DEVICES={cvd!r}, must be {want!r}")
    import torch
    n = torch.cuda.device_count()
    if n != 1:
        raise SystemExit(f"refusing to run: {n} visible CUDA devices, must be exactly 1")
    print(f"[GPU] CUDA_VISIBLE_DEVICES={cvd}, visible={n}, "
          f"name={torch.cuda.get_device_name(0)}", flush=True)


def build_llm(model_id, **kw):
    from vllm import LLM
    return LLM(model=model_id, max_model_len=MAX_MODEL_LEN,
               gpu_memory_utilization=kw.pop("gpu_memory_utilization", GPU_MEM_UTIL),
               generation_config="vllm", **kw)


def log_sampling(sp, llm=None, label="offline"):
    f = ["temperature", "top_p", "top_k", "min_p", "repetition_penalty",
         "presence_penalty", "frequency_penalty", "max_tokens", "stop", "n", "seed"]
    vals = {k: getattr(sp, k, None) for k in f}
    print(f"[SAMPLING/{label}] first request: {vals}", flush=True)
    greedy = (vals["temperature"] == 0.0 and vals["repetition_penalty"] == 1.0
              and vals["top_p"] == 1.0 and vals["top_k"] in (0, -1))
    print(f"[SAMPLING/{label}] greedy = {greedy}", flush=True)
    if llm is not None:
        try:
            d = llm.llm_engine.model_config.get_diff_sampling_param()
            print(f"[SAMPLING/{label}] model generation_config overrides: "
                  f"{d if d else '{} (none -- pinned to vllm)'}", flush=True)
        except Exception as e:
            print(f"[SAMPLING/{label}] could not read: {type(e).__name__}", flush=True)
    return greedy


def user_message(q):
    return f"{q}\n{INSTRUCTION}"


def chat_prefix(tok, q, system=None):
    msgs = ([{"role": "system", "content": system}] if system else [])
    msgs.append({"role": "user", "content": user_message(q)})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def cut_prefix(tok, token_ids, frac):
    """Week 1 cut rule: back to the nearest line break, else the nearest space."""
    n = len(token_ids)
    k = int(n * frac)
    if k <= 0:
        return "", "empty_no_tokens"
    text = tok.decode(token_ids[:k], skip_special_tokens=True)
    nl = text.rfind("\n")
    if nl > 0:
        return text[: nl + 1], "linebreak"
    stripped = text.rstrip()
    sp = max(stripped.rfind(" "), stripped.rfind("\t"))
    if sp > 0:
        return text[: sp + 1], "whitespace"
    return "", "empty_no_boundary"


def load_split(dataset, split):
    return read_jsonl(SPLITS / SPLIT_FILE[dataset].format(split))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    return path


def score_answer(gold, answer):
    from math_verify import parse, verify
    try:
        g = parse("\\boxed{" + str(gold) + "}")
    except Exception as e:
        return False, f"gold_parse_error:{type(e).__name__}"
    try:
        p = parse(answer)
    except Exception as e:
        return False, f"pred_parse_error:{type(e).__name__}"
    if not p:
        return False, "no_answer_extracted"
    try:
        return bool(verify(g, p)), ""
    except Exception as e:
        return False, f"verify_error:{type(e).__name__}"
