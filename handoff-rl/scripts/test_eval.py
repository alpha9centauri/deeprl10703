"""Evaluate a checkpoint on the Week 5 TEST split in restart mode.

Same rule as the DEV evaluator: where the small model stops at the marker, the
answer is the saved 7B big-alone answer for that question. The 7B reference here
is the self-routing phase's `sr-refbig-*`, generated on these exact questions
with the pinned settings, so nothing is regenerated for it.

cost = small tokens before the marker x 1 + 7B big-alone tokens x 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    C_BIG_BIG, C_BIG_SMALL, MARKER, MAX_TOKENS, ROOT, RUNS, SMALL_MODEL,
    build_llm, chat_prefix, guard_gpu, load_split, log_sampling, read_jsonl,
    score_answer, write_jsonl,
)

SCORED = ROOT / "results" / "scored"


def big_ref(ds):
    rows = read_jsonl(SCORED / f"sr-refbig-{ds}.jsonl")
    return {r["id"]: r for r in rows}


def eval_one(llm, tok, sp, ds, run_name):
    rows = load_split(ds, "test")
    big = big_ref(ds)
    prompts = [chat_prefix(tok, r["question"]) for r in rows]
    outs = llm.generate(prompts, sp, use_tqdm=False)
    recs, missing = [], []
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        handoff = (c.finish_reason == "stop" and c.stop_reason == MARKER)
        small_tok = len(c.token_ids)
        if handoff:
            b = big.get(r["id"])
            if b is None:
                missing.append(r["id"]); continue
            correct, big_tok = bool(b["correct"]), b["gen_tokens"]
        else:
            correct, _ = score_answer(r["gold"], c.text)
            big_tok = 0
        recs.append({"id": r["id"], "dataset": ds, "gold": r["gold"],
                     "level": r.get("level"), "handoff": handoff,
                     "handoff_at_start": bool(handoff and not c.text.strip()),
                     "correct": correct, "small_tokens": small_tok,
                     "big_tokens": big_tok,
                     "cost": small_tok * C_BIG_SMALL + big_tok * C_BIG_BIG,
                     "finish": c.finish_reason})
    p = write_jsonl(RUNS / f"test_{run_name}_{ds}.jsonl", recs)
    n = len(recs)
    hr = 100.0 * sum(r["handoff"] for r in recs) / n
    acc = 100.0 * sum(r["correct"] for r in recs) / n
    cost = sum(r["cost"] for r in recs) / n
    print(f"[MISSING] handed-off questions with no saved 7B answer: {len(missing)}",
          flush=True)
    print(f"[TEST/{run_name}/{ds}] n={n} handoff {hr:.2f}% accuracy {acc:.2f}% "
          f"cost {cost:.1f}", flush=True)
    print(f"  -> {p}", flush=True)
    return f"{ds} handoff {hr:.1f}% acc {acc:.2f} cost {cost:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--datasets", default="gsm8k,math")
    args = ap.parse_args()

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    llm = build_llm(args.model_path)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS,
                        stop=[MARKER], include_stop_str_in_output=False)
    log_sampling(sp, llm, "offline-small")
    print(f"[SETUP] model={args.model_path} split=TEST mode=RESTART", flush=True)
    out = [eval_one(llm, tok, sp, ds, args.run_name)
           for ds in args.datasets.split(",")]
    print(f"[ALERT] {args.run_name} | " + " | ".join(out))


if __name__ == "__main__":
    main()
