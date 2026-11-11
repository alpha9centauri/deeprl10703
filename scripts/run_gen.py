"""Run one model over one dataset and save the raw generations.

Raw generations are written to results/baselines/raw/<run_name>.jsonl before
anything is scored, and are rewritten after every chunk so a crash cannot lose the
whole run. Scoring happens in score.py, never here, so a scoring change never
requires regenerating.

GPU safety: this script refuses to start unless CUDA_VISIBLE_DEVICES is exactly
"1" and exactly one device is visible.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    BIG_MODEL,
    DATA,
    GPU_MEM_UTIL,
    MAX_MODEL_LEN,
    MAX_TOKENS,
    RAW,
    SMALL_MODEL,
    TEMPERATURE,
    chat_prefix,
    read_jsonl,
    write_jsonl,
)

CHUNK = 256


def guard_gpu():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != "1":
        raise SystemExit(f"refusing to run: CUDA_VISIBLE_DEVICES={cvd!r}, must be '1'")
    import torch

    n = torch.cuda.device_count()
    if n != 1:
        raise SystemExit(f"refusing to run: {n} visible CUDA devices, must be exactly 1")
    print(f"[GPU] CUDA_VISIBLE_DEVICES={cvd}, visible devices={n}, "
          f"name={torch.cuda.get_device_name(0)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math500"], required=True)
    ap.add_argument("--model", choices=["small", "big"], required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--max-questions", type=int, default=None,
                    help="only run the first N questions; for smoke tests")
    args = ap.parse_args()

    guard_gpu()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_id = SMALL_MODEL if args.model == "small" else BIG_MODEL
    data_file = DATA / ("gsm8k_test.jsonl" if args.dataset == "gsm8k"
                        else "math500_test.jsonl")
    rows = read_jsonl(data_file)
    if args.max_questions:
        rows = rows[: args.max_questions]

    tok = AutoTokenizer.from_pretrained(model_id)
    prompts = [chat_prefix(tok, r["question"]) for r in rows]

    llm = LLM(
        model=model_id,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEM_UTIL,
    )
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS)

    out_path = RAW / f"{args.run_name}.jsonl"
    results = []
    t0 = time.time()
    total = len(rows)
    print(f"[PROGRESS] done=0 total={total}", flush=True)
    for s in range(0, total, CHUNK):
        batch_rows = rows[s : s + CHUNK]
        batch_prompts = prompts[s : s + CHUNK]
        outs = llm.generate(batch_prompts, sp, use_tqdm=False)
        for r, prompt, o in zip(batch_rows, batch_prompts, outs):
            c = o.outputs[0]
            results.append({
                "id": r["id"],
                "dataset": r["dataset"],
                "level": r["level"],
                "subject": r["subject"],
                "gold": r["gold"],
                "run_name": args.run_name,
                "model": model_id,
                "prompt": prompt,
                "output": c.text,
                "full_answer": c.text,
                "gen_tokens": len(c.token_ids),
                "gen_token_ids": list(c.token_ids),
                "finish_reason": c.finish_reason,
            })
        write_jsonl(out_path, results)  # rewritten each chunk, atomic
        done = len(results)
        el = time.time() - t0
        rate = done / el if el else 0
        print(f"[PROGRESS] done={done} total={total}", flush=True)
        print(f"[RATE] {rate:.2f} q/s, elapsed {el/60:.1f} min, "
              f"eta {(total-done)/rate/60 if rate else float('nan'):.1f} min", flush=True)

    wall = time.time() - t0
    mean_tok = sum(r["gen_tokens"] for r in results) / max(len(results), 1)
    print(f"[DONE] {args.run_name}: {len(results)} rows -> {out_path}")
    print(f"[DONE] wall {wall/60:.1f} min, mean generated tokens {mean_tok:.1f}")


if __name__ == "__main__":
    main()
