"""Shared pieces for handoff-rl: paths, prompt construction, cutting, scoring.

Every generation run in this project uses the settings fixed here, so a run cannot
silently differ from the pre-registration.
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

# Week 5 on: three models, so a router has somewhere to route. SMALL_MODEL and
# BIG_MODEL stay named because the Week 1-4 scripts and every frozen table use
# them. MID_MODEL is new and has no Week 1-4 results.
MODELS = {"small": SMALL_MODEL, "mid": MID_MODEL, "big": BIG_MODEL}

# Generation settings, used everywhere (PREREG step 5).
TEMPERATURE = 0.0
MAX_TOKENS = 2048
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

# Cost model for the ceiling (PREREG step 8).
C_SMALL = 1.0
C_BIG_DEFAULT = 5.0
C_BIG_SWEEP = (3.0, 5.0, 10.0)

CUTS = (25, 50, 75)
DATASETS = ("gsm8k", "math500")

# The Week 5 splits. The Week 1-4 files in data/ are the frozen reference sets and
# are not listed here, so a split name can never silently resolve to one.
SPLITS = ("train", "dev", "test")
SPLIT_DATASETS = ("gsm8k", "math")


def split_file(dataset, split):
    """Path to a Week 5 split, checked against prereg/PROTOCOL.md's names."""
    if dataset not in SPLIT_DATASETS:
        raise ValueError(f"dataset must be one of {SPLIT_DATASETS}, got {dataset!r}")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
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
