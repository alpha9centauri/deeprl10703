"""Evaluate a warm-up on DEV in RESTART mode.

The small model generates with "<HANDOFF>" as a stop string. Where it stops at
the marker, the answer is the saved 7B big-alone answer for that same question --
no continuation, no prefix reuse. Any handed-off question lacking a saved
big-alone answer is reported and generated separately (expected: none).

cost = small tokens before the marker x 1 + 7B big-alone tokens x 5
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    C_BIG_BIG, C_BIG_SMALL, MARKER, MAX_TOKENS, RUNS, SEED_DEV_EVAL, SMALL_MODEL,
    build_llm, chat_prefix, guard_gpu, load_split, log_sampling, read_jsonl, write_jsonl,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math"], required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    rows = load_split(args.dataset, "dev")
    rng = np.random.default_rng(SEED_DEV_EVAL)
    idx = sorted(rng.choice(len(rows), size=min(args.n, len(rows)),
                            replace=False).tolist())
    sub = [rows[i] for i in idx]
    big = {r["id"]: r for r in
           read_jsonl(RUNS / f"devref_big_{args.dataset}_{args.n}.jsonl")}

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    prompts = [chat_prefix(tok, r["question"]) for r in sub]
    llm = build_llm(args.model_path)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS,
                        stop=[MARKER], include_stop_str_in_output=False)
    log_sampling(sp, llm, "offline-small")
    print(f"[SETUP] model={args.model_path} n={len(sub)} stop={[MARKER]} mode=RESTART",
          flush=True)

    outs = llm.generate(prompts, sp, use_tqdm=False)
    recs, missing = [], []
    for r, o in zip(sub, outs):
        c = o.outputs[0]
        handoff = (c.finish_reason == "stop" and c.stop_reason == MARKER)
        small_tok = len(c.token_ids)
        if handoff:
            b = big.get(r["id"])
            if b is None:
                missing.append(r["id"])
                continue
            correct, big_tok = bool(b["correct"]), b["big_tokens"]
        else:
            from main1_common import score_answer
            correct, _ = score_answer(r["gold"], c.text)
            big_tok = 0
        recs.append({"id": r["id"], "dataset": args.dataset, "gold": r["gold"],
                     "handoff": handoff,
                     "handoff_at_start": bool(handoff and not c.text.strip()),
                     "correct": correct, "small_tokens": small_tok,
                     "big_tokens": big_tok,
                     "cost": small_tok * C_BIG_SMALL + big_tok * C_BIG_BIG,
                     "finish": c.finish_reason})
    p = write_jsonl(RUNS / f"eval_{args.run_name}_{args.dataset}.jsonl", recs)
    n = len(recs)
    hr = 100.0 * sum(r["handoff"] for r in recs) / n
    at_start = sum(r["handoff_at_start"] for r in recs)
    acc = 100.0 * sum(r["correct"] for r in recs) / n
    cost = sum(r["cost"] for r in recs) / n
    print(f"[MISSING] handed-off questions with no saved big-alone answer: "
          f"{len(missing)}", flush=True)
    print(f"[EVAL/{args.run_name}/{args.dataset}] n={n} handoff {hr:.2f}% "
          f"(at start {at_start}, mid {int(hr*n/100)-at_start}) "
          f"accuracy {acc:.2f}% cost {cost:.1f}")
    print(f"[ALERT] {args.run_name} {args.dataset} | handoff {hr:.1f}% acc {acc:.2f} "
          f"cost {cost:.0f}")
    print(f"  -> {p}")


if __name__ == "__main__":
    main()
