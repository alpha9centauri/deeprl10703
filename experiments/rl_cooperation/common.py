"""Settings, prompt and scorer shared by every experiment in this folder.

Copied from the repository's scripts/common.py and scripts/score.py at commit 2a65b02
rather than imported, so this folder stays self-contained. They are kept identical on
purpose: the prompt must match the one every earlier result used, and an answer must
be judged correct by the same math-verify call. Change them here only together with
the originals, and say so in the commit.

The frozen data splits are the one thing read from outside the folder.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SPLITS = REPO / "data" / "splits"
DATA = HERE / "data"
RESULTS = HERE / "results"

MODELS = {"small": "Qwen/Qwen2.5-1.5B-Instruct", "large": "Qwen/Qwen2.5-7B-Instruct"}
GPUS = {"small": "A10", "large": "L40S"}
COST_WEIGHT = {"small": 1, "large": 5}

TEMPERATURE = 0.0
MAX_TOKENS = 2048
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85
VLLM_VERSION = "0.21.0"
TRANSFORMERS_VERSION = "5.8.1"

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def user_message(question):
    return f"{question}\n{INSTRUCTION}"


def chat_prefix(tokenizer, question):
    """Prompt text up to the point where the assistant turn begins."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message(question)}],
        tokenize=False, add_generation_prompt=True)


def score_one(gold, answer):
    """(correct, note). A parse or verify failure is recorded, never silent."""
    from math_verify import parse, verify
    try:
        g = parse("\\boxed{" + str(gold) + "}")
    except Exception as e:
        return False, f"gold_parse_error: {type(e).__name__}"
    try:
        p = parse(answer)
    except Exception as e:
        return False, f"pred_parse_error: {type(e).__name__}"
    if not p:
        return False, "no_answer_extracted"
    try:
        return bool(verify(g, p)), ""
    except Exception as e:
        return False, f"verify_error: {type(e).__name__}"


def split_path(dataset, split):
    return SPLITS / f"{dataset}_{split}.jsonl"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
