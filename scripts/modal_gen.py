"""Batch generation on Modal: three-model baselines over the Week 5 splits.

run_gen.py cannot do this. It refuses to start unless CUDA_VISIBLE_DEVICES is "1",
and requirements-gpu.txt pins vllm to 0.19.1 because the lab box runs driver 530.
Modal has current drivers, so the pin goes away here.

That has a cost worth stating plainly: vllm's batched greedy decoding is not
bit-for-bit reproducible across versions, so these generations are NOT comparable
to the Week 1-4 numbers, which came from 0.19.1 on the lab box. Every number in one
table has to come from one stack (PROTOCOL.md rule 2). All three models are
generated here, with the version recorded on every row, so the stack is auditable.

Output goes to a Modal volume in exactly the shape score.py reads, so the whole
CPU analysis path works unchanged:

    modal run scripts/modal_gen.py --model small --dataset gsm8k --split dev
    modal volume get handoff-rl-results small-gsm8k-dev.jsonl results/raw/
    python scripts/score.py --run small-gsm8k-dev

One container per model, each holding a whole GPU, so there is nothing to split and
no memory contention. This is batch generation only — the live endpoints the
gateway routes to are a separate concern and do not belong in a measurement path.
"""
import json
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from common import (
    MODAL_GPUS,
    MODELS,
    RAW,
    SPLIT_DATASETS,
    SPLITS,
    TRANSFORMERS_VERSION,
    VLLM_VERSION,
    read_jsonl,
    split_file,
)

# The vllm pin, the model ids and the GPU each model gets all live in common.py,
# shared with modal_serve.py so the demo cannot drift from the measurements.
GPUS = MODAL_GPUS

CHUNK = 256
TIMEOUT = 4 * 60 * 60          # max allowed is 24 h; a split should take well under 1
APP = "handoff-rl-gen"
RESULTS_VOLUME = "handoff-rl-results"

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    # the prompt must be built by the same code the frozen runs used, so the
    # repo's own common.py goes in rather than a copy of its constants
    .add_local_file(str(SCRIPTS / "common.py"), "/root/common.py")
)

hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
results = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)

VOLUMES = {
    "/root/.cache/huggingface": hf_cache,
    "/root/.cache/vllm": vllm_cache,
    "/outputs": results,
}

app = modal.App(APP)


def generate(model_key, rows, run_name, dataset, split, logprobs):
    """Greedy-decode every row and write results/<run_name>.jsonl to the volume.

    Runs inside the container. Rewrites the whole file each chunk, like
    run_gen.py, so a crash mid-run leaves a readable partial file rather than
    nothing. Record shape matches run_gen.py's baseline mode exactly, plus the
    stack provenance the comparability rule needs.
    """
    sys.path.insert(0, "/root")
    from common import MAX_MODEL_LEN, MAX_TOKENS, TEMPERATURE, GPU_MEM_UTIL, chat_prefix

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import vllm

    model_id = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(model_id)
    prompts = [chat_prefix(tok, r["question"]) for r in rows]

    # generation_config="vllm" ignores the model's own generation_config.json.
    # Qwen2.5-Instruct ships do_sample with temperature 0.7, top_p 0.8, top_k 20 and
    # a repetition_penalty of 1.1 (1.5B) or 1.05 (3B, 7B). temperature=0 below
    # overrides the temperature but NOT the repetition penalty, which reweights the
    # logits and so changes which token is argmax -- greedy decoding stops being
    # greedy. gateway_workers.py passes the same, so all Week 5 paths agree.
    llm = LLM(model=model_id, max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=GPU_MEM_UTIL, generation_config="vllm")
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                        logprobs=0 if logprobs else None)

    out_path = Path("/outputs") / f"{run_name}.jsonl"
    done = []
    t0 = time.time()
    total = len(rows)
    print(f"[PROGRESS] done=0 total={total}", flush=True)
    for s in range(0, total, CHUNK):
        outs = llm.generate(prompts[s : s + CHUNK], sp, use_tqdm=False)
        for r, prompt, o in zip(rows[s : s + CHUNK], prompts[s : s + CHUNK], outs):
            c = o.outputs[0]
            rec = {
                "id": r["id"],
                "dataset": r["dataset"],
                "level": r.get("level"),
                "subject": r.get("subject"),
                "gold": r["gold"],
                "run_name": run_name,
                "mode": "baseline",
                "model": model_id,
                "cut": None,
                "prompt": prompt,
                "output": c.text,
                "gen_tokens": len(c.token_ids),
                "gen_token_ids": list(c.token_ids),
                "finish_reason": c.finish_reason,
                "full_answer": c.text,
                # provenance: which stack produced this, so tables cannot mix two
                "split": split,
                "vllm_version": vllm.__version__,
                "gpu": GPUS[model_key],
            }
            if logprobs:
                lp = []
                for pos, tid in enumerate(c.token_ids):
                    entry = c.logprobs[pos] if c.logprobs else None
                    lp.append(entry[tid].logprob if entry and tid in entry else None)
                rec["gen_logprobs"] = lp
            done.append(rec)

        tmp = out_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w") as f:
            for rec in done:
                f.write(json.dumps(rec) + "\n")
        tmp.replace(out_path)
        results.commit()

        el = time.time() - t0
        rate = len(done) / el if el else 0
        print(f"[PROGRESS] done={len(done)} total={total}", flush=True)
        print(f"[RATE] {rate:.2f} q/s, elapsed {el/60:.1f} min, "
              f"eta {(total-len(done))/rate/60 if rate else float('nan'):.1f} min",
              flush=True)

    wall = time.time() - t0
    mean_tok = sum(r["gen_tokens"] for r in done) / max(len(done), 1)
    trunc = sum(1 for r in done if r["finish_reason"] == "length")
    print(f"[DONE] {run_name}: {len(done)} rows -> {out_path}")
    print(f"[DONE] wall {wall/60:.1f} min, mean generated tokens {mean_tok:.1f}, "
          f"hit the {MAX_TOKENS}-token cap {trunc}")
    return {"run_name": run_name, "n": len(done), "wall_min": wall / 60,
            "mean_gen_tokens": mean_tok, "hit_cap": trunc,
            "vllm_version": vllm.__version__, "gpu": GPUS[model_key],
            "model": model_id}


# One function per model because Modal fixes gpu= at decoration time. Three thin
# wrappers beat a factory here: the GPU each model gets is visible in the source.
@app.function(image=image, gpu=GPUS["small"], volumes=VOLUMES, timeout=TIMEOUT)
def gen_small(rows, run_name, dataset, split, logprobs):
    return generate("small", rows, run_name, dataset, split, logprobs)


@app.function(image=image, gpu=GPUS["medium"], volumes=VOLUMES, timeout=TIMEOUT)
def gen_medium(rows, run_name, dataset, split, logprobs):
    return generate("medium", rows, run_name, dataset, split, logprobs)


@app.function(image=image, gpu=GPUS["large"], volumes=VOLUMES, timeout=TIMEOUT)
def gen_large(rows, run_name, dataset, split, logprobs):
    return generate("large", rows, run_name, dataset, split, logprobs)


FUNCS = {"small": gen_small, "medium": gen_medium, "large": gen_large}


@app.local_entrypoint()
def main(model: str, dataset: str, split: str, logprobs: bool = False,
         limit: int = 0, run_name: str = ""):
    """Send one split to one model. Default run name is <model>-<dataset>-<split>."""
    if model not in MODELS:
        raise SystemExit(f"--model must be one of {tuple(MODELS)}, got {model!r}")
    if dataset not in SPLIT_DATASETS:
        raise SystemExit(f"--dataset must be one of {SPLIT_DATASETS}, got {dataset!r}")
    if split not in SPLITS:
        raise SystemExit(f"--split must be one of {SPLITS}, got {split!r}")

    path = split_file(dataset, split)
    if not path.exists():
        raise SystemExit(f"{path} does not exist; run scripts/make_splits.py first")
    rows = read_jsonl(path)
    if limit:
        rows = rows[:limit]

    run_name = run_name or f"{model}-{dataset}-{split}"
    if limit:
        run_name += f"-first{limit}"
    local = RAW / f"{run_name}.jsonl"
    if local.exists():
        raise SystemExit(f"{local} already exists; this is a run of record. Move it "
                         f"or pass --run-name to generate under a different name.")

    print(f"{run_name}: {len(rows)} questions from {path.name} -> {MODELS[model]} "
          f"on {GPUS[model]}, vllm {VLLM_VERSION}")
    summary = FUNCS[model].remote(rows, run_name, dataset, split, logprobs)
    print(json.dumps(summary, indent=2))
    print(f"\nnow bring it down and score it:\n"
          f"  modal volume get {RESULTS_VOLUME} {run_name}.jsonl results/raw/\n"
          f"  python scripts/score.py --run {run_name}")
