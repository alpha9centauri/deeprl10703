"""Week 2b B1: extra sampled answers from the small model.

Temperature 0.7, top_p 0.95, max_tokens 2048, max_model_len 4096, n samples per
question, fixed seed, same prompt and chat template as Week 1. Raw output is saved
before anything is scored or compared.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DATA,
    GPU_MEM_UTIL,
    MAX_MODEL_LEN,
    MAX_TOKENS,
    RAW,
    SMALL_MODEL,
    chat_prefix,
    read_jsonl,
    write_jsonl,
)

CHUNK = 128


def guard_gpu():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != "1":
        raise SystemExit(f"refusing to run: CUDA_VISIBLE_DEVICES={cvd!r}, must be '1'")
    import torch
    n = torch.cuda.device_count()
    if n != 1:
        raise SystemExit(f"refusing to run: {n} visible CUDA devices, must be exactly 1")
    print(f"[GPU] CUDA_VISIBLE_DEVICES={cvd}, visible={n}, "
          f"name={torch.cuda.get_device_name(0)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math500"], required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-questions", type=int, default=None)
    args = ap.parse_args()

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    rows = read_jsonl(DATA / ("gsm8k_test.jsonl" if args.dataset == "gsm8k"
                              else "math500_test.jsonl"))
    if args.max_questions:
        rows = rows[: args.max_questions]
    prompts = [chat_prefix(tok, r["question"]) for r in rows]

    llm = LLM(model=SMALL_MODEL, max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=GPU_MEM_UTIL)
    # one fixed seed for the whole run, so the sample set is reproducible
    sp = SamplingParams(n=args.n_samples, temperature=args.temperature,
                        top_p=args.top_p, max_tokens=MAX_TOKENS, seed=args.seed)

    out_path = RAW / f"{args.run_name}.jsonl"
    results, t0, total = [], time.time(), len(rows)
    print(f"[PROGRESS] done=0 total={total}", flush=True)
    for s in range(0, total, CHUNK):
        outs = llm.generate(prompts[s: s + CHUNK], sp, use_tqdm=False)
        for r, prompt, o in zip(rows[s: s + CHUNK], prompts[s: s + CHUNK], outs):
            results.append({
                "id": r["id"], "dataset": r["dataset"], "level": r["level"],
                "gold": r["gold"], "run_name": args.run_name, "prompt": prompt,
                "seed": args.seed, "temperature": args.temperature, "top_p": args.top_p,
                "samples": [{"text": c.text, "gen_tokens": len(c.token_ids),
                             "finish_reason": c.finish_reason} for c in o.outputs],
            })
        write_jsonl(out_path, results)
        done, el = len(results), time.time() - t0
        print(f"[PROGRESS] done={done} total={total}", flush=True)
        print(f"[RATE] {done/el:.2f} q/s, elapsed {el/60:.1f} min", flush=True)

    wall = time.time() - t0
    tot_tok = sum(s["gen_tokens"] for r in results for s in r["samples"])
    per_q = tot_tok / max(len(results), 1)
    print(f"[DONE] {args.run_name}: {len(results)} rows -> {out_path}")
    print(f"[DONE] wall {wall/60:.1f} min; sample tokens per question (all "
          f"{args.n_samples}): {per_q:.1f}")
    print(f"[ALERT] {args.run_name} finished | {len(results)} rows, "
          f"wall {wall/60:.1f} min, {per_q:.1f} sample tokens/question")


if __name__ == "__main__":
    main()
