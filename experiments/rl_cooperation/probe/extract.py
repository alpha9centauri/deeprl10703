"""Hidden states of the 1.5B reading its own cached answer, for the probe check.

    cd experiments/rl_cooperation
    .venv/bin/modal run probe/extract.py --limit 8 --tag smoke --splits dev
    .venv/bin/modal run --detach probe/extract.py
    .venv/bin/modal run --detach probe/extract.py::partner   # the 7B on the prompt only
    .venv/bin/modal volume get rl-coop-probe full data/probe/ --force

For every question, the unchanged Qwen2.5-1.5B-Instruct reads the prompt and then E1's
greedy answer, and keeps layers 7, 14, 21 and 28 at the last prompt token, 64, 128, 256
and 512 tokens into the answer, and the last answer token. A point past the end of a
shorter answer is left as zeros and marked unavailable. Answers are retokenized from
text, so a position can differ from vLLM's count by a token or two.
"""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from common import GPUS, MODELS, TRANSFORMERS_VERSION, read_jsonl, split_path

LAYERS = (7, 14, 21, 28)
POINTS = (0, 64, 128, 256, 512)      # tokens into the answer; the end is added after
SPLITS = ("train", "dev", "test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.9.0", f"transformers=={TRANSFORMERS_VERSION}", "numpy")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(HERE / "common.py"), "/root/common.py")
)
out_volume = modal.Volume.from_name("rl-coop-probe", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": modal.Volume.from_name("huggingface-cache", create_if_missing=True),
           "/out": out_volume}
app = modal.App("rl-coop-probe")


@app.function(image=image, gpu=GPUS["small"], volumes=VOLUMES, timeout=3 * 60 * 60)
def extract(rows, split, tag):
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from common import chat_prefix
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELS["small"])
    model = AutoModelForCausalLM.from_pretrained(MODELS["small"], dtype=torch.bfloat16).cuda().eval()
    n_pts = len(POINTS) + 1
    states = np.zeros((len(rows), n_pts, len(LAYERS), model.config.hidden_size), np.float16)
    available = np.zeros((len(rows), n_pts), bool)
    answer_tokens = np.zeros(len(rows), np.int32)
    with torch.no_grad():
        for i, r in enumerate(rows):
            prompt = tok(chat_prefix(tok, r["question"]), add_special_tokens=False)["input_ids"]
            answer = tok(r["output"], add_special_tokens=False)["input_ids"]
            ids = torch.tensor([prompt + answer], device="cuda")
            hidden = model.model(input_ids=ids, output_hidden_states=True).hidden_states
            stack = torch.stack([hidden[layer][0] for layer in LAYERS], 1)
            last = len(prompt) - 1
            where = [last + t if t <= len(answer) else None for t in POINTS] + [last + len(answer)]
            for k, pos in enumerate(where):
                if pos is not None:
                    states[i, k] = stack[pos].float().cpu().numpy()
                    available[i, k] = True
            answer_tokens[i] = len(answer)
    out = Path("/out") / tag
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{split}.npz", states=states, available=available,
             answer_tokens=answer_tokens, ids=np.array([r["id"] for r in rows]))
    out_volume.commit()
    return {"split": split, "n": len(rows), "available": available.mean(0).round(3).tolist()}


@app.local_entrypoint()
def main(limit: int = 0, tag: str = "full", splits: str = ",".join(SPLITS)):
    calls = []
    for split in splits.split(","):
        qs = {r["id"]: r["question"] for r in read_jsonl(split_path("math", split))}
        rows = [{"id": r["id"], "question": qs[r["id"]], "output": r["output"]}
                for r in read_jsonl(HERE / "data" / "full" / f"scored_small_{split}.jsonl")]
        calls.append(extract.spawn(rows[:limit] if limit else rows, split, tag))
    for call in calls:
        print(call.get())


@app.function(image=image, gpu=GPUS["large"], volumes=VOLUMES, timeout=3 * 60 * 60)
def extract_partner(rows, split, tag):
    """The 7B reading the prompt only: the same layers at the last prompt token."""
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from common import chat_prefix
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELS["large"])
    model = AutoModelForCausalLM.from_pretrained(MODELS["large"], dtype=torch.bfloat16).cuda().eval()
    states = np.zeros((len(rows), len(LAYERS), model.config.hidden_size), np.float16)
    prompt_tokens = np.zeros(len(rows), np.int32)
    with torch.no_grad():
        for i, r in enumerate(rows):
            prompt = tok(chat_prefix(tok, r["question"]), add_special_tokens=False)["input_ids"]
            hidden = model.model(input_ids=torch.tensor([prompt], device="cuda"),
                                 output_hidden_states=True).hidden_states
            states[i] = torch.stack([hidden[layer][0, -1] for layer in LAYERS]).float().cpu().numpy()
            prompt_tokens[i] = len(prompt)
    out = Path("/out") / tag
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"partner_{split}.npz", states=states, prompt_tokens=prompt_tokens,
             ids=np.array([r["id"] for r in rows]))
    out_volume.commit()
    return {"split": split, "n": len(rows), "prompt_tokens": float(prompt_tokens.mean())}


@app.local_entrypoint()
def partner(limit: int = 0, tag: str = "full", splits: str = ",".join(SPLITS)):
    calls = []
    for split in splits.split(","):
        qs = {r["id"]: r["question"] for r in read_jsonl(split_path("math", split))}
        rows = [{"id": r["id"], "question": qs[r["id"]]}
                for r in read_jsonl(HERE / "data" / "full" / f"scored_small_{split}.jsonl")]
        calls.append(extract_partner.spawn(rows[:limit] if limit else rows, split, tag))
    for call in calls:
        print(call.get())
