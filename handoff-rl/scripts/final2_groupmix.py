"""Does the handoff DECISION vary inside a GRPO prompt group?

GRPO computes its advantage within the group of `num_generations` samples drawn
for one prompt. If all eight samples make the same handoff choice, the decision
gets no gradient from that group no matter what the reward is worth -- the
rewards can still differ through correctness, so TRL's `frac_reward_zero_std`
stays near zero and hides this completely.

The training runs only saved per-step aggregates, so this replays the rollout:
load a merged checkpoint, draw the same kind of prompts the trainer drew
(75/25 MATH, same pool), sample `num_generations` completions per prompt at the
training temperature, and count the groups whose handoff decisions are mixed.
No training, no gradient -- generation only.

Every checkpoint is measured on the SAME prompts, so differences between them
are policy differences and not a change of questions.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    INSTRUCTION, MARKER, RUNS, SMALL_MODEL, build_llm, guard_gpu, log_sampling,
    read_jsonl,
)

SEED_MIX = 50301


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-prompts", type=int, default=320)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--math-frac", type=float, default=0.75)
    args = ap.parse_args()

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    pool = read_jsonl(RUNS / "final2_pool.jsonl")
    m = [r for r in pool if r["pool_dataset"] == "math"]
    g = [r for r in pool if r["pool_dataset"] == "gsm8k"]
    rng = np.random.default_rng(SEED_MIX)
    n_m = int(round(args.math_frac * args.n_prompts))
    draw = ([m[i] for i in rng.integers(0, len(m), n_m)]
            + [g[i] for i in rng.integers(0, len(g), args.n_prompts - n_m)])
    rng.shuffle(draw)

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    texts = [tok.apply_chat_template(
        [{"role": "user", "content": f"{r['question']}\n{INSTRUCTION}"}],
        tokenize=False, add_generation_prompt=True) for r in draw]

    llm = build_llm(args.model_path)
    sp = SamplingParams(n=args.num_generations, temperature=args.temperature,
                        top_p=1.0, max_tokens=args.max_completion_length,
                        stop=[MARKER], include_stop_str_in_output=False)
    log_sampling(sp, llm, "offline-small")
    print(f"[SETUP] {args.tag} model={args.model_path} prompts={len(texts)} "
          f"n={args.num_generations} T={args.temperature}", flush=True)

    outs = llm.generate(texts, sp, use_tqdm=False)
    per_group, rows = [], []
    for r, o in zip(draw, outs):
        d = [(c.finish_reason == "stop" and c.stop_reason == MARKER)
             for c in o.outputs]
        k = sum(d)
        per_group.append(k)
        rows.append({"id": r["id"], "dataset": r["pool_dataset"],
                     "level": r.get("level"), "n_handoff": k, "n": len(d)})
    k = np.array(per_group)
    n = args.num_generations
    res = {"tag": args.tag, "model_path": args.model_path,
           "n_prompts": len(k), "num_generations": n,
           "temperature": args.temperature,
           "marginal_handoff_rate_pct": round(100 * float(k.sum()) / (len(k) * n), 2),
           "mixed_group_pct": round(100 * float(((k > 0) & (k < n)).mean()), 2),
           "all_handoff_pct": round(100 * float((k == n).mean()), 2),
           "no_handoff_pct": round(100 * float((k == 0).mean()), 2),
           "counts_hist": {str(i): int((k == i).sum()) for i in range(n + 1)}}
    # what a policy with the same marginal rate but independent per-sample
    # coin flips would give, as the reference for "is this group structure
    # degenerate or not"
    p = float(k.sum()) / (len(k) * n)
    res["mixed_group_pct_if_iid"] = round(100 * (1 - p ** n - (1 - p) ** n), 2)
    d = RUNS / "final2_groupmix"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / f"{args.tag}.json", "w"), indent=2)
    with open(d / f"{args.tag}_per_prompt.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(res, indent=2))
    print(f"[ALERT] groupmix {args.tag} | mixed {res['mixed_group_pct']}% "
          f"(iid would be {res['mixed_group_pct_if_iid']}%) | "
          f"rate {res['marginal_handoff_rate_pct']}%")
    print(f"  -> {d}/{args.tag}.json")


if __name__ == "__main__":
    main()
