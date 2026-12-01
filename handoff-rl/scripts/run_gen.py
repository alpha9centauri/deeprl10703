"""Generation runs: the four baselines and the six handoff continuations.

Raw generations are written to results/raw/<run_name>.jsonl before anything is
scored, and are rewritten after every chunk so a crash cannot lose the whole run.
Scoring happens in score.py, never here.

GPU safety: this script refuses to start unless CUDA_VISIBLE_DEVICES is exactly
"1" and exactly one device is visible, so a mis-set launcher cannot reach GPU 0.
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
    cut_prefix,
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
    ap.add_argument("--mode", choices=["baseline", "handoff"], required=True)
    ap.add_argument("--dataset", choices=["gsm8k", "math500"], required=True)
    ap.add_argument("--model", choices=["small", "big"], required=True)
    ap.add_argument("--cut", type=int, default=None, help="handoff cut percent (25/50/75)")
    ap.add_argument("--source-run", default=None, help="raw run name to cut, for handoff")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--max-questions", type=int, default=None, help="smoke tests only")
    ap.add_argument("--logprobs", action="store_true",
                    help="also return and save the log-prob of each generated token")
    args = ap.parse_args()

    if args.mode == "handoff":
        if args.cut is None or args.source_run is None:
            raise SystemExit("--mode handoff needs --cut and --source-run")
        if args.model != "big":
            raise SystemExit("handoff continuations are run by the big model")

    guard_gpu()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_id = SMALL_MODEL if args.model == "small" else BIG_MODEL
    data_file = DATA / ("gsm8k_test.jsonl" if args.dataset == "gsm8k" else "math500_test.jsonl")
    rows = read_jsonl(data_file)
    if args.max_questions:
        rows = rows[: args.max_questions]

    tok = AutoTokenizer.from_pretrained(model_id)

    # Build prompts.
    prefix_info = {}
    if args.mode == "baseline":
        prompts = [chat_prefix(tok, r["question"]) for r in rows]
    else:
        src = {r["id"]: r for r in read_jsonl(RAW / f"{args.source_run}.jsonl")}
        missing = [r["id"] for r in rows if r["id"] not in src]
        if missing:
            raise SystemExit(f"source run {args.source_run} is missing {len(missing)} ids")
        small_tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
        prompts = []
        for r in rows:
            ids = src[r["id"]]["gen_token_ids"]
            ptext, how = cut_prefix(small_tok, ids, args.cut / 100.0)
            n_prefix = len(small_tok(ptext, add_special_tokens=False)["input_ids"]) if ptext else 0
            prefix_info[r["id"]] = {
                "prefix_text": ptext,
                "cut_rule": how,
                "small_tokens_before_cut": n_prefix,
                "small_tokens_full": len(ids),
                "small_full_output": src[r["id"]]["output"],
            }
            # assistant prefix: continue the final message, do not start a new turn
            prompts.append(chat_prefix(tok, r["question"]) + ptext)
        used = {}
        for v in prefix_info.values():
            used[v["cut_rule"]] = used.get(v["cut_rule"], 0) + 1
        print(f"[CUT] rule counts at {args.cut}%: {used}", flush=True)

    llm = LLM(
        model=model_id,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEM_UTIL,
    )
    # logprobs=0 asks vLLM for the log-prob of the chosen token only, which is all
    # the Week 2 features need; it does not change decoding, which stays greedy.
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                        logprobs=0 if args.logprobs else None)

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
            rec = {
                "id": r["id"],
                "dataset": r["dataset"],
                "level": r["level"],
                "subject": r["subject"],
                "gold": r["gold"],
                "run_name": args.run_name,
                "mode": args.mode,
                "model": model_id,
                "cut": args.cut,
                "prompt": prompt,
                "output": c.text,
                "gen_tokens": len(c.token_ids),
                "gen_token_ids": list(c.token_ids),
                "finish_reason": c.finish_reason,
            }
            if args.logprobs:
                # c.logprobs[i] maps token id -> Logprob for position i; with
                # logprobs=0 the only entry is the token that was actually emitted
                lp = []
                for pos, tid in enumerate(c.token_ids):
                    entry = c.logprobs[pos] if c.logprobs else None
                    lp.append(entry[tid].logprob if entry and tid in entry else None)
                rec["gen_logprobs"] = lp
            if args.mode == "handoff":
                pi = prefix_info[r["id"]]
                rec.update(
                    {
                        "prefix_text": pi["prefix_text"],
                        "cut_rule": pi["cut_rule"],
                        "small_tokens_before_cut": pi["small_tokens_before_cut"],
                        "small_tokens_full": pi["small_tokens_full"],
                        "small_full_output": pi["small_full_output"],
                        # what gets scored: the prefix plus what the big model added
                        "full_answer": pi["prefix_text"] + c.text,
                        "big_tokens": len(c.token_ids),
                    }
                )
            else:
                rec["full_answer"] = c.text
            results.append(rec)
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
    print(f"[ALERT] {args.run_name} finished | {len(results)} rows, wall {wall/60:.1f} min, "
          f"mean gen tokens {mean_tok:.1f}")


if __name__ == "__main__":
    main()
