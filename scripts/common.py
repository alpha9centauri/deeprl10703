"""Shared pieces for handoff-rl: paths, prompt construction, cutting, scoring.

Historical two-worker runs use the settings fixed here. The gateway experiment
records its own limits and three-worker roster in each run's manifest.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = ROOT / "results" / "raw"
SCORED = ROOT / "results" / "scored"
TABLES = ROOT / "tables"
PLOTS = ROOT / "plots"
PREREG = ROOT / "prereg"
# Committed GRPO feasibility logs, read by the analysis scripts. The GPU
# training scripts write fresh runs to runs/<name>/ instead, so a new run
# cannot overwrite the logs of record.
GRPO_LOGS = ROOT / "grpo_logs"

SMALL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MID_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BIG_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# The keys are the gateway's worker names, and their order is the capability
# ranking: --upward-only reads list(MODELS).index(worker) to stop a router
# escalating downwards, so reordering this dict changes routing behaviour.
MODELS = {"small": SMALL_MODEL, "medium": MID_MODEL, "large": BIG_MODEL}

# Generation settings, used everywhere (PREREG step 5).
TEMPERATURE = 0.0
MAX_TOKENS = 2048
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85

# The Modal stack, shared by modal_gen.py and modal_serve.py so a measurement and
# a demo cannot run different vllm versions. Pinned to the version Modal's own vllm
# example builds; 0.34.0 is current but wants torch 2.14 and is unverified here.
VLLM_VERSION = "0.21.0"
TRANSFORMERS_VERSION = "5.8.1"
# Week 1 ran the 7B on a 24 GB A5000, so an A10 fits it too and bills less per
# second; L40S trades that for throughput. Compare billed seconds before settling.
MODAL_GPUS = {"small": "A10", "medium": "A10", "large": "L40S"}

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

# Cost model for the ceiling (PREREG step 8).
C_SMALL = 1.0
C_BIG_DEFAULT = 5.0
C_BIG_SWEEP = (3.0, 5.0, 10.0)

CUTS = (25, 50, 75)
DATASETS = ("gsm8k", "math500")

# The Week 5 splits only. The frozen Week 1-4 files in data/ are deliberately not
# listed, so a split name cannot silently resolve to one.
SPLITS = ("train", "dev", "test")
SPLIT_DATASETS = ("gsm8k", "math")


def split_file(dataset, split):
    """Path to a Week 5 split, named as prereg/PROTOCOL.md names it."""
    return DATA / "splits" / f"{dataset}_{split}.jsonl"


def user_message(question: str) -> str:
    """The question followed by the fixed instruction."""
    return f"{question}\n{INSTRUCTION}"


def chat_prefix(tokenizer, question: str) -> str:
    """Prompt text up to the point where the assistant turn begins."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message(question)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def cut_prefix(tokenizer, token_ids, frac):
    """Cut a saved generation at `frac` of its generated tokens.

    The cut is moved back to the nearest earlier line break so it cannot split a
    word or a line. If there is no earlier line break it is moved back to the
    nearest earlier whitespace instead, which keeps the prefix a whole number of
    words and keeps it from collapsing to nothing on short single-line answers.
    Returns (prefix_text, how) where `how` records which rule applied, so the
    report can say how often each was used.
    """
    n = len(token_ids)
    k = int(n * frac)
    if k <= 0:
        return "", "empty_no_tokens"
    text = tokenizer.decode(token_ids[:k], skip_special_tokens=True)
    nl = text.rfind("\n")
    if nl > 0:
        return text[: nl + 1], "linebreak"
    # no earlier line break: fall back to the nearest earlier whitespace
    stripped = text.rstrip()
    sp = max(stripped.rfind(" "), stripped.rfind("\t"))
    if sp > 0:
        return text[: sp + 1], "whitespace"
    return "", "empty_no_boundary"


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
