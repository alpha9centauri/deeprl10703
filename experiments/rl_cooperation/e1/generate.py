"""Generate E1's cached environment on Modal.

For every MATH train, dev and test question: the 1.5B's greedy answer with per-token
logprobs, the 7B's greedy answer, and the 1.5B's final-layer hidden state at the last
prompt token. The three run in parallel on their own GPUs and write to the
`rl-coop-e1` volume chunk by chunk, so a dropped connection loses at most one chunk.

    cd experiments/rl_cooperation
    .venv/bin/modal run e1/generate.py --limit 8 --tag smoke --splits dev   # check shapes first
    .venv/bin/modal run --detach e1/generate.py                        # the real run
    .venv/bin/modal volume get rl-coop-e1 full data/ --force

Settings come from common.py, which matches the project's: greedy, 2,048 max tokens,
vLLM 0.21.0 with generation_config="vllm" so the checkpoint's repetition penalty does not
quietly turn greedy decoding into something else.
"""
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from common import (GPU_MEM_UTIL, GPUS, MAX_MODEL_LEN, MAX_TOKENS, MODELS, TEMPERATURE,
                    TRANSFORMERS_VERSION, VLLM_VERSION, read_jsonl, sha256, split_path)

SPLITS = ("train", "dev", "test")
CHUNK = 512
TIMEOUT = 4 * 60 * 60

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}", "numpy")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(HERE / "common.py"), "/root/common.py")
)
out_volume = modal.Volume.from_name("rl-coop-e1", create_if_missing=True)
VOLUMES = {
    "/root/.cache/huggingface": modal.Volume.from_name("huggingface-cache", create_if_missing=True),
    "/root/.cache/vllm": modal.Volume.from_name("vllm-cache", create_if_missing=True),
    "/out": out_volume,
}
app = modal.App("rl-coop-e1")


def _generate(model_key, rows, split, tag):
    sys.path.insert(0, "/root")
    from common import chat_prefix
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import vllm

    model_id = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(model_id)
    prompts = [chat_prefix(tok, r["question"]) for r in rows]
    llm = LLM(model=model_id, max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=GPU_MEM_UTIL, generation_config="vllm")
    keep_logprobs = model_key == "small"
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                        logprobs=0 if keep_logprobs else None)

    path = Path("/out") / tag / f"{model_key}_{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done, t0 = [], time.time()
    for s in range(0, len(rows), CHUNK):
        outs = llm.generate(prompts[s:s + CHUNK], sp, use_tqdm=False)
        for r, o in zip(rows[s:s + CHUNK], outs):
            c = o.outputs[0]
            rec = {"id": r["id"], "level": r.get("level"), "subject": r.get("subject"),
                   "gold": r["gold"], "output": c.text, "gen_tokens": len(c.token_ids),
                   "finish_reason": c.finish_reason, "prompt_tokens": len(o.prompt_token_ids),
                   "model": model_id, "vllm_version": vllm.__version__}
            if keep_logprobs:
                rec["gen_logprobs"] = [c.logprobs[k][t].logprob
                                       for k, t in enumerate(c.token_ids)]
            done.append(rec)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(d) + "\n" for d in done))
        tmp.replace(path)
        out_volume.commit()
        print(f"[{model_key} {split}] {len(done)}/{len(rows)} "
              f"in {(time.time() - t0) / 60:.1f} min", flush=True)
    return {"model": model_key, "split": split, "n": len(done),
            "minutes": (time.time() - t0) / 60, "vllm": vllm.__version__}


@app.function(image=image, gpu=GPUS["small"], volumes=VOLUMES, timeout=TIMEOUT)
def gen_small(rows, split, tag):
    return _generate("small", rows, split, tag)


@app.function(image=image, gpu=GPUS["large"], volumes=VOLUMES, timeout=TIMEOUT)
def gen_large(rows, split, tag):
    return _generate("large", rows, split, tag)


@app.function(image=image, gpu=GPUS["small"], volumes=VOLUMES, timeout=TIMEOUT)
def embed_small(rows, split, tag):
    """The 1.5B's final-layer hidden state at the last prompt token, one row per question."""
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from common import chat_prefix
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = MODELS["small"]
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).cuda().eval()
    prompts = [chat_prefix(tok, r["question"]) for r in rows]
    states = []
    with torch.no_grad():
        for s in range(0, len(prompts), 16):
            batch = tok(prompts[s:s + 16], return_tensors="pt", padding=True,
                        add_special_tokens=False).to("cuda")
            # the base transformer only: the LM head's logits over the 152k-token
            # vocabulary are what ran a long test prompt out of memory, and the
            # final-norm state it returns is the one the hidden_states path gave
            hidden = model.model(**batch).last_hidden_state
            # left padding puts every prompt's last token in the final position
            states.append(hidden[:, -1, :].float().cpu().numpy().astype(np.float16))
    arr = np.concatenate(states)
    path = Path("/out") / tag / f"embed_{split}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    (path.with_suffix(".ids.json")).write_text(json.dumps([r["id"] for r in rows]))
    out_volume.commit()
    return {"model": "embed", "split": split, "n": len(rows), "shape": list(arr.shape)}


@app.local_entrypoint()
def main(limit: int = 0, tag: str = "full", splits: str = ",".join(SPLITS)):
    calls, manifest = [], {"tag": tag, "splits": {}}
    for split in splits.split(","):
        rows = read_jsonl(split_path("math", split))
        manifest["splits"][split] = {"n": len(rows), "sha256": sha256(split_path("math", split))}
        if limit:
            rows = rows[:limit]
        for fn in (gen_small, gen_large, embed_small):
            calls.append(fn.spawn(rows, split, tag))
    for call in calls:
        print(call.get())
    with out_volume.batch_upload(force=True) as up:
        from io import BytesIO
        up.put_file(BytesIO(json.dumps(manifest, indent=2).encode()), f"/{tag}/manifest.json")
    print(f"done; pull with: modal volume get rl-coop-e1 {tag} data/ --force")


@app.local_entrypoint()
def embed_only(splits: str = "test", tag: str = "full", check_dev: int = 64):
    """Rerun only the embeddings, plus a few dev rows under tag "check" to compare."""
    calls = [embed_small.spawn(read_jsonl(split_path("math", sp)), sp, tag)
             for sp in splits.split(",")]
    if check_dev:
        calls.append(embed_small.spawn(read_jsonl(split_path("math", "dev"))[:check_dev],
                                       "dev", "check"))
    for call in calls:
        print(call.get())
