"""E3: the 7B taking over a partial answer by continuing it, or by reading it as a draft.

For every MATH dev question, the 1.5B's greedy answer from E1's cache is cut at the last
line break at or before 128, 256 and 512 tokens; only answers still running past a cut are
used. The 7B then answers each prefix two ways, greedy with 2,048 new tokens:

  continue  the partial is placed as the start of the 7B's own answer, and it continues
  draft     the partial is shown in the user turn as a colleague's possibly wrong attempt

Restart, the 7B answering from scratch, is already in E1's cache. Defined in
prereg/PREREG_DEEP.md, committed before this ran.

    cd experiments/rl_cooperation
    .venv/bin/modal run e3/generate.py --limit 8 --tag smoke
    .venv/bin/modal run --detach e3/generate.py --tag full
    .venv/bin/modal volume get rl-coop-e3 full data/e3/ --force
"""
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from common import (DATA, GPU_MEM_UTIL, GPUS, INSTRUCTION, MAX_MODEL_LEN, MAX_TOKENS, MODELS,
                    TEMPERATURE, TRANSFORMERS_VERSION, VLLM_VERSION, read_jsonl, split_path)

CUTS = (128, 256, 512)
DRAFT_NOTE = ("A colleague started this solution; it may contain errors. "
              "Use it if it helps, otherwise solve the problem yourself.")
TIMEOUT = 4 * 60 * 60

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(HERE / "common.py"), "/root/common.py")
)
out_volume = modal.Volume.from_name("rl-coop-e3", create_if_missing=True)
VOLUMES = {
    "/root/.cache/huggingface": modal.Volume.from_name("huggingface-cache", create_if_missing=True),
    "/root/.cache/vllm": modal.Volume.from_name("vllm-cache", create_if_missing=True),
    "/out": out_volume,
}
app = modal.App("rl-coop-e3")


def prefixes(tok, rows):
    """(row, cut, partial text) for every cut the answer is still running past."""
    out = []
    for r in rows:
        ids = tok(r["output"], add_special_tokens=False)["input_ids"]
        for cut in CUTS:
            if len(ids) <= cut:
                continue
            head = tok.decode(ids[:cut])
            brk = head.rfind("\n")
            if brk > 0:
                out.append((r, cut, head[:brk + 1]))
    return out


@app.function(image=image, gpu=GPUS["large"], volumes=VOLUMES, timeout=TIMEOUT)
def take_over(rows, mode, tag):
    sys.path.insert(0, "/root")
    from common import chat_prefix
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import vllm

    tok = AutoTokenizer.from_pretrained(MODELS["large"])
    items = prefixes(tok, rows)
    if mode == "continue":
        prompts = [chat_prefix(tok, r["question"]) + part for r, _, part in items]
    else:
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": f"{r['question']}\n\n{DRAFT_NOTE}\n\n{part}\n\n{INSTRUCTION}"}],
            tokenize=False, add_generation_prompt=True) for r, _, part in items]
    llm = LLM(model=MODELS["large"], max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=GPU_MEM_UTIL, generation_config="vllm")
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    t0 = time.time()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    done = []
    for (r, cut, part), o in zip(items, outs):
        c = o.outputs[0]
        done.append({"id": r["id"], "level": r.get("level"), "gold": r["gold"],
                     "small_correct": r["correct"], "cut": cut, "mode": mode,
                     "partial": part, "partial_tokens": len(tok(part, add_special_tokens=False)["input_ids"]),
                     "output": c.text, "gen_tokens": len(c.token_ids),
                     "finish_reason": c.finish_reason, "prompt_tokens": len(o.prompt_token_ids),
                     "vllm_version": vllm.__version__})
    path = Path("/out") / tag / f"{mode}_dev.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(d) + "\n" for d in done))
    out_volume.commit()
    return {"mode": mode, "n": len(done), "minutes": (time.time() - t0) / 60}


@app.local_entrypoint()
def main(limit: int = 0, tag: str = "full"):
    questions = {r["id"]: r["question"] for r in read_jsonl(split_path("math", "dev"))}
    rows = [{**r, "question": questions[r["id"]]}
            for r in read_jsonl(DATA / "full" / "scored_small_dev.jsonl")]
    if limit:
        rows = rows[:limit]
    calls = [take_over.spawn(rows, mode, tag) for mode in ("continue", "draft")]
    for call in calls:
        print(call.get())
