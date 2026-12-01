"""Build the GRPO prompt pool and precompute the 7B's from-scratch answers.

In restart mode the 7B always solves the bare question, so its answer does not
depend on anything the small model does. Precomputing it once removes the live
server from the training loop entirely, which is what lets both GPUs train at
the same time.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    BIG_MODEL, C_BIG_BIG, MAX_TOKENS, RUNS, build_llm, chat_prefix, guard_gpu,
    load_split, log_sampling, read_jsonl, score_answer, write_jsonl,
)

SEED_POOL = 50201
N_MATH, N_GSM = 3000, 1000


def build_pool():
    used = set()
    for ds in ("gsm8k", "math"):
        used |= {r["id"] for r in read_jsonl(RUNS / f"e1_warmup_{ds}.jsonl")}
    pool = []
    for ds, n in (("math", N_MATH), ("gsm8k", N_GSM)):
        avail = [r for r in load_split(ds, "train") if r["id"] not in used]
        rng = np.random.default_rng(SEED_POOL)
        idx = sorted(rng.choice(len(avail), size=min(n, len(avail)),
                                replace=False).tolist())
        pool += [{**avail[i], "pool_dataset": ds} for i in idx]
    return pool, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()

    pool, used = build_pool()
    if args.shard == 0:
        write_jsonl(RUNS / "final2_pool.jsonl", pool)
        json.dump({"seed": SEED_POOL, "n_math": N_MATH, "n_gsm8k": N_GSM,
                   "n_total": len(pool), "excluded_warmup_ids": len(used),
                   "ids": [r["id"] for r in pool]},
                  open(RUNS / "final2_pool_manifest.json", "w"), indent=2)
    shard = [r for i, r in enumerate(pool) if i % args.n_shards == args.shard]
    print(f"[SETUP] pool {len(pool)} (excluding {len(used)} warm-up ids); "
          f"shard {args.shard}/{args.n_shards} -> {len(shard)}", flush=True)

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    tok = AutoTokenizer.from_pretrained(BIG_MODEL)
    llm = build_llm(BIG_MODEL)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    log_sampling(sp, llm, "offline-7B")

    prompts = [chat_prefix(tok, r["question"]) for r in shard]
    t0 = time.time()
    print(f"[PROGRESS] done=0 total={len(shard)}", flush=True)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    recs = []
    for r, o in zip(shard, outs):
        c = o.outputs[0]
        ok, _ = score_answer(r["gold"], c.text)
        recs.append({"id": r["id"], "dataset": r["pool_dataset"], "gold": r["gold"],
                     "level": r.get("level"), "big_correct": bool(ok),
                     "big_tokens": len(c.token_ids),
                     "big_cost": len(c.token_ids) * C_BIG_BIG,
                     "big_text": c.text})
    p = write_jsonl(RUNS / f"final2_pool_big_shard{args.shard}.jsonl", recs)
    print(f"[PROGRESS] done={len(recs)} total={len(shard)}", flush=True)
    print(f"[DONE] shard {args.shard}: {len(recs)} in {(time.time()-t0)/60:.1f} min -> {p}")
    print(f"[ALERT] final2 pool shard {args.shard} done | {len(recs)} rows")


if __name__ == "__main__":
    main()
