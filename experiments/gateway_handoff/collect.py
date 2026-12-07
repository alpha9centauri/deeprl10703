"""Collect restart-mode Qwen outputs in resumable, bounded Modal calls."""
import argparse
import concurrent.futures
import datetime as dt
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
BANK = ROOT / "runs" / "gateway-handoff"
MODELS = {
    "small": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "large": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
}
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
CHECKPOINT = 256
app = modal.App("gateway-handoff-rq2")
image = (modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
         .entrypoint([]).uv_pip_install("vllm==0.19.1", "transformers==5.20.2", "tokenizers==0.23.3")
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_NO_USAGE_STATS": "1"}))
limits = dict(image=image, cpu=(2, 4), memory=(8192, 32768), timeout=5400,
              startup_timeout=600, max_containers=2, scaledown_window=4,
              volumes={"/root/.cache/huggingface": modal.Volume.from_name("gateway-final-hf-cache")})


def generate(worker, batches):
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model, revision = MODELS[worker]
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    engine = LLM(model=model, revision=revision, tokenizer_revision=revision,
                 generation_config="vllm", max_model_len=4096, gpu_memory_utilization=0.85,
                 dtype="bfloat16")
    sampling = SamplingParams(temperature=0.0, max_tokens=2048)
    meta = dict(model=model, revision=revision, vllm=vllm.__version__, transformers=transformers.__version__,
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0), instruction=INSTRUCTION,
                checkpoint=CHECKPOINT, context=4096, cap=2048, temperature=0.0)
    for key, questions in batches:
        start = time.monotonic()
        prompts = [tok.apply_chat_template([{"role": "user", "content": q + "\n" + INSTRUCTION}],
                                           tokenize=False, add_generation_prompt=True) for _, q in questions]
        outputs = engine.generate(prompts, sampling, use_tqdm=False)
        rows = []
        for (qid, _), out in zip(questions, outputs, strict=True):
            sample = out.outputs[0]
            ids = list(sample.token_ids)
            row = dict(id=qid, text=sample.text, tokens=len(ids), finish=sample.finish_reason)
            if worker == "small" and len(ids) > CHECKPOINT:
                row["prefix_ids"] = ids[:CHECKPOINT]
                row["prefix"] = tok.decode(ids[:CHECKPOINT], skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False).rstrip("\ufffd")
                if not sample.text.startswith(row["prefix"]):
                    raise RuntimeError(f"Decoded prefix disagrees with the generated text for {qid}")
            rows.append(row)
        yield key, dict(meta=meta, wall_seconds=time.monotonic()-start, rows=rows)


@app.function(gpu="A10", **limits)
def small(batches):
    yield from generate("small", batches)


@app.function(gpu="L40S", **limits)
def large(batches):
    yield from generate("large", batches)


def tasks(worker, batch_size, selected, transfer=False, fresh=False, diverse=False):
    import numpy as np

    batches = []
    splits = (("gsm8k","test"),) if transfer else (("math", "train"), ("gsm8k", "train"), ("math", "dev"), ("math", "test"))
    if fresh:
        splits = (("math","fresh"),)
    if diverse:
        from data import DIVERSE_SPLITS
        splits = [("math" if split == "reserve" else "numina", split) for split in DIVERSE_SPLITS]
    for dataset, split in splits:
        if (selected and split not in selected) or (worker == "large" and split == "test"):
            continue
        if fresh or diverse:
            from data import questions
            rows = questions(split)
        else:
            with (ROOT / "data/splits" / f"{dataset}_{split}.jsonl").open() as handle:
                rows = [json.loads(line) for line in handle]
        if split == "dev":
            indices = sorted(np.random.default_rng(40203).choice(len(rows), 1000, replace=False))
            rows = [rows[i] for i in indices]
        for start in range(0, len(rows), batch_size):
            subset = [(r["id"], r["question"]) for r in rows[start:start + batch_size]]
            fingerprint = hashlib.sha256(json.dumps(subset, ensure_ascii=False).encode()).hexdigest()[:12]
            target = "transfer" if transfer else split
            key = f"{worker}/{dataset}_{target}/{start:05d}-{fingerprint}"
            if not (BANK / "raw" / (key + ".json.gz")).exists():
                batches.append((key, subset))
    return batches


def collect_worker(worker, requests):
    fn = small if worker == "small" else large
    expected = dict(requests)
    for key, data in fn.remote_gen(requests):
        expected_ids = [r[0] for r in expected.pop(key)]
        if [r["id"] for r in data["rows"]] != expected_ids:
            raise ValueError(f"Worker returned different IDs for {key}")
        path = BANK / "raw" / (key + ".json.gz")
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(gzip.compress(json.dumps(data, ensure_ascii=False).encode(), compresslevel=3, mtime=0))
        os.replace(temp, path)
        print(f"{key}  n={len(expected_ids)}  seconds={data['wall_seconds']:.1f}", flush=True)
    if expected:
        raise RuntimeError(f"Missing {len(expected)} worker batches")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    from data import DIVERSE_SPLITS
    ap.add_argument("--splits", nargs="+", choices=["train", "dev", "test", *DIVERSE_SPLITS])
    ap.add_argument("--gsm8k-transfer", action="store_true", help="Collect the archived GSM8K test split for transfer")
    ap.add_argument("--fresh-math", action="store_true", help="Collect the disjoint MATH follow-up")
    ap.add_argument("--diverse", action="store_true", help="Collect the new training and evaluation manifests")
    ap.add_argument("--shards", type=int, choices=[1, 2], default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--credit-balance", type=float, required=True, help="Confirmed remaining credits in USD")
    args = ap.parse_args()
    if sum((args.gsm8k_transfer, args.fresh_math, args.diverse)) > 1:
        ap.error("Select one evaluation population per collection")
    queue = {worker: tasks(worker, args.batch, args.splits, args.gsm8k_transfer, args.fresh_math, args.diverse)
             for worker in dict.fromkeys(args.workers)}
    jobs = [(worker, batches[i::args.shards]) for worker, batches in queue.items()
            for i in range(args.shards) if batches[i::args.shards]]
    if not jobs:
        return
    BANK.mkdir(parents=True, exist_ok=True)
    with (BANK / "reservations.jsonl").open("a+") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger.seek(0)
        prior = sum(json.loads(line)["upper_usd"] for line in ledger if line.strip())
        # A per-call ceiling includes 90 minutes of compute, 10 of startup and 10 of drain.
        # $3.30/hour exceeds the published L40S, four CPUs and 32 GiB combined.
        ceiling = 1 + len(jobs) * 110 / 60 * 3.30
        if prior + ceiling + 5 > args.credit_balance:
            raise RuntimeError("Insufficient confirmed credits for the calls and shutdown margin")
        record = dict(at=dt.datetime.now(dt.timezone.utc).isoformat(), upper_usd=ceiling,
                      workers=[(k, len(v)) for k, v in jobs], credit_balance=args.credit_balance)
        with modal.enable_output(), app.run() as deployment:
            record["app_id"] = deployment.app_id
            ledger.write(json.dumps(record) + "\n")
            ledger.flush()
            os.fsync(ledger.fileno())
            print(record, flush=True)
            with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
                futures = [pool.submit(collect_worker, worker, batches) for worker, batches in jobs]
                for future in concurrent.futures.as_completed(futures):
                    future.result()


if __name__ == "__main__":
    main()
