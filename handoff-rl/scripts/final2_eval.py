"""Evaluate one final2 checkpoint on DEV in RESTART mode, both datasets.

Same restart rule as final1_eval.py: where the small model stops at the marker,
the answer is the saved 7B big-alone answer for that question. Both datasets run
inside one vLLM engine because standing up an engine costs more than the
generation itself at n=1000, and there are 8 checkpoints to get through.

cost = small tokens before the marker x 1 + 7B big-alone tokens x 5
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    C_BIG_BIG, C_BIG_SMALL, MARKER, MAX_TOKENS, RUNS, SEED_DEV_EVAL, SMALL_MODEL,
    build_llm, chat_prefix, guard_gpu, load_split, log_sampling, read_jsonl,
    score_answer, write_jsonl,
)


def eval_one(llm, tok, sp, ds, n, run_name):
    rows = load_split(ds, "dev")
    rng = np.random.default_rng(SEED_DEV_EVAL)
    idx = sorted(rng.choice(len(rows), size=min(n, len(rows)),
                            replace=False).tolist())
    sub = [rows[i] for i in idx]
    big = {r["id"]: r for r in read_jsonl(RUNS / f"devref_big_{ds}_{n}.jsonl")}

    prompts = [chat_prefix(tok, r["question"]) for r in sub]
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
            correct, _ = score_answer(r["gold"], c.text)
            big_tok = 0
        recs.append({"id": r["id"], "dataset": ds, "gold": r["gold"],
                     "handoff": handoff,
                     "handoff_at_start": bool(handoff and not c.text.strip()),
                     "correct": correct, "small_tokens": small_tok,
                     "big_tokens": big_tok,
                     "cost": small_tok * C_BIG_SMALL + big_tok * C_BIG_BIG,
                     "finish": c.finish_reason})
    p = write_jsonl(RUNS / f"eval_{run_name}_{ds}.jsonl", recs)
    m = len(recs)
    hr = 100.0 * sum(r["handoff"] for r in recs) / m
    at_start = sum(r["handoff_at_start"] for r in recs)
    acc = 100.0 * sum(r["correct"] for r in recs) / m
    cost = sum(r["cost"] for r in recs) / m
    print(f"[MISSING] handed-off questions with no saved big-alone answer: "
          f"{len(missing)}", flush=True)
    print(f"[EVAL/{run_name}/{ds}] n={m} handoff {hr:.2f}% "
          f"(at start {at_start}, mid {int(round(hr*m/100))-at_start}) "
          f"accuracy {acc:.2f}% cost {cost:.1f}", flush=True)
    print(f"  -> {p}", flush=True)
    return hr, acc, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--datasets", default="gsm8k,math")
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    llm = build_llm(args.model_path)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS,
                        stop=[MARKER], include_stop_str_in_output=False)
    log_sampling(sp, llm, "offline-small")
    print(f"[SETUP] model={args.model_path} n={args.n} stop={[MARKER]} "
          f"mode=RESTART", flush=True)

    out = []
    for ds in args.datasets.split(","):
        hr, acc, cost = eval_one(llm, tok, sp, ds, args.n, args.run_name)
        out.append(f"{ds} handoff {hr:.1f}% acc {acc:.2f} cost {cost:.0f}")
    print(f"[ALERT] {args.run_name} | " + " | ".join(out))


if __name__ == "__main__":
    main()
