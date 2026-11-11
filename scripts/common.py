"""Shared pieces: paths, model ids, generation settings, prompt construction.

Every run in this project uses the settings fixed here, so two runs cannot
silently differ from each other.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = ROOT / "results" / "baselines" / "raw"
SCORED = ROOT / "results" / "baselines" / "scored"
TABLES = ROOT / "tables"

SMALL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BIG_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# Generation settings, used by every run.
TEMPERATURE = 0.0          # greedy
MAX_TOKENS = 2048
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

DATASETS = ("gsm8k", "math500")


def user_message(question: str) -> str:
    """The question followed by the fixed instruction."""
    return f"{question}\n{INSTRUCTION}"


def chat_prefix(tokenizer, question: str) -> str:
    """Prompt text up to the point where the assistant turn begins.

    Uses each model's own chat template, so the 1.5B and the 7B each see the
    format they were trained on.
    """
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message(question)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    """Write atomically, so an interrupted run cannot leave a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    return path
