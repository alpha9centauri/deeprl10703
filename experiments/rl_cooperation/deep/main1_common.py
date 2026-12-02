"""The subset of handoff-rl/scripts/main1_common.py that grpo.py and warmup.py import.

Vendored from fix-rollout-logprobs (0a802be) under its original name, so the two
vendored scripts import it unchanged. Values are identical to the original, with two
exceptions. RUNS comes from HANDOFF_RUNS, because the runs live on a Modal volume
rather than the lab machine. guard_gpu keeps only its real check, exactly one visible
GPU, and drops the lab's CUDA_VISIBLE_DEVICES="1" pin, which means nothing on Modal.
"""
import json
import os
from pathlib import Path

RUNS = Path(os.environ.get("HANDOFF_RUNS", Path(__file__).resolve().parent.parent
                           / "data" / "deep" / "runs"))
SMALL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
MARKER = "<HANDOFF>"
C_BIG_SMALL, C_BIG_BIG = 1.0, 5.0
SEED_WARMUP_HOLDOUT = 40202


def guard_gpu():
    import torch
    n = torch.cuda.device_count()
    if n != 1:
        raise SystemExit(f"refusing to run: {n} visible CUDA devices, must be exactly 1")
    print(f"[GPU] visible={n}, name={torch.cuda.get_device_name(0)}", flush=True)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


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
