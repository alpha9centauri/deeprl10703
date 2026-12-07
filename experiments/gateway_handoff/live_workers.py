"""Dispatch real short prefixes and conditionally run only the selected continuation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess

import modal

from collect import INSTRUCTION, MODELS, image, limits

app = modal.App("gateway-handoff-live")
resources = dict(limits, image=image.add_local_python_source("collect"), timeout=900, max_containers=1)


def generate(worker, stage, rows):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    model, revision = MODELS[worker]
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    engine = LLM(model=model,revision=revision,tokenizer_revision=revision,generation_config="vllm",
                 dtype="bfloat16",max_model_len=4096,gpu_memory_utilization=0.85)
    limit = {"prefix":256, "resume":1792, "big":2048}[stage]
    prompts = []
    for r in rows:
        text = tokenizer.apply_chat_template([{"role":"user", "content":r["question"]+"\n"+INSTRUCTION}],
                                             tokenize=False,add_generation_prompt=True)
        ids = tokenizer(text,add_special_tokens=False)["input_ids"]
        prompts.append({"prompt_token_ids":ids+(r["prefix_ids"] if stage=="resume" else [])})
    answers = []
    for r, gen in zip(rows,engine.generate(prompts,SamplingParams(temperature=0.0,max_tokens=limit),
                                          use_tqdm=False),strict=True):
        out = gen.outputs[0]
        ids = list(out.token_ids)
        item = dict(id=r["id"], text=out.text, tokens=len(ids), finish=out.finish_reason)
        if stage == "prefix":
            item.update(ids=ids, text=tokenizer.decode(ids, skip_special_tokens=True,
                        clean_up_tokenization_spaces=False).rstrip("\ufffd"))
        if stage == "resume":
            item["full_text"] = tokenizer.decode(r["prefix_ids"]+ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)
        answers.append(item)
    return answers


@app.function(gpu="A10", **resources)
def small(stage, rows):
    return generate("small", stage, rows)


@app.function(gpu="L40S", **resources)
def large(rows):
    return generate("large", "big", rows)


def main():
    from data import HERE, WORK, load, save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-python", type=Path, required=True)
    parser.add_argument("--credit-balance", type=float, required=True)
    args = parser.parse_args()
    audit = HERE/"live_audit.py"
    root = WORK/"live"
    subprocess.run([args.policy_python, audit, "prepare"], check=True)
    entry = load(root/"entry.json.gz")
    with (WORK/"reservations.jsonl").open("a+") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger.seek(0)
        previous = sum(json.loads(line)["upper_usd"] for line in ledger if line.strip())
        # Three calls, each with 15 minutes for work, 10 for startup and 10 for drain.
        upper = 1+3*(35/60)*3.30
        if previous+upper+5>args.credit_balance:
            raise RuntimeError("Insufficient credits for the bounded deployment audit")
        with modal.enable_output(), app.run() as deployed:
            record = dict(at=datetime.now(timezone.utc).isoformat(), upper_usd=upper, app_id=deployed.app_id,
                          credit_balance=args.credit_balance, workers=["prefix","resume","direct7"])
            ledger.write(json.dumps(record)+"\n")
            ledger.flush()
            os.fsync(ledger.fileno())
            queried = [dict(id=r["id"], question=r["question"]) for r in entry if not r["early"]]
            save(root/"prefix.json.gz", small.remote("prefix",queried) if queried else [])
            subprocess.run([args.policy_python, audit, "reconsider"], check=True)
            routes = load(root/"routes.json.gz")
            direct = [dict(id=r["id"],question=r["question"]) for r in routes if r["early"] or r.get("late")]
            resume = [dict(id=r["id"],question=r["question"],prefix_ids=r["prefix_ids"]) for r in routes
                      if "prefix_ids" in r and not r["late"]]
            with ThreadPoolExecutor(2) as pool:
                pending = {}
                if direct:
                    pending["large"] = pool.submit(large.remote,direct)
                if resume:
                    pending["small"] = pool.submit(small.remote,"resume",resume)
                for label in ("small","large"):
                    save(root/f"{label}.json.gz",pending[label].result() if label in pending else [])
    subprocess.run([args.policy_python, audit, "finish"], check=True)


if __name__ == "__main__":
    main()
