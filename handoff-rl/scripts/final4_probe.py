"""final4 step 1: pick a sampling temperature. Measurement only, no training.

final3 run D showed the 2,048 cap does not by itself close the train/eval gap:
evaluation is greedy and clips 4% of MATH self-answers, but training samples at
temperature 0.9 and still clipped 33%. A clipped self-answer has no \\boxed{} and
is scored wrong, so that share of the reward is an artefact.

Lowering the temperature shortens completions, but too low collapses the
exploration GRPO needs: if every sample in a prompt group makes the same handoff
choice, the decision gets no within-group gradient. So both are measured on the
same prompts at each temperature, and the rule is the highest temperature that
is under 10% self-answer clip AND at or above 50% mixed groups.

One engine, three sampling settings, 200 MATH prompts from the GRPO pool.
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

SEED_PROBE = 50401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=2048)
    ap.add_argument("--temperatures", default="0.9,0.7,0.6")
    ap.add_argument("--clip-max", type=float, default=0.10)
    ap.add_argument("--mixed-min", type=float, default=0.50)
    args = ap.parse_args()

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    pool = [r for r in read_jsonl(RUNS / "final2_pool.jsonl")
            if r["pool_dataset"] == "math"]
    rng = np.random.default_rng(SEED_PROBE)
    idx = sorted(rng.choice(len(pool), size=min(args.n_prompts, len(pool)),
                            replace=False).tolist())
    draw = [pool[i] for i in idx]
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    texts = [tok.apply_chat_template(
        [{"role": "user", "content": f"{r['question']}\n{INSTRUCTION}"}],
        tokenize=False, add_generation_prompt=True) for r in draw]

    llm = build_llm(args.model_path)
    print(f"[SETUP] {len(texts)} MATH prompts x {args.num_generations} samples, "
          f"cap {args.max_completion_length}", flush=True)

    rows = []
    for T in [float(x) for x in args.temperatures.split(",")]:
        sp = SamplingParams(n=args.num_generations, temperature=T, top_p=1.0,
                            max_tokens=args.max_completion_length,
                            stop=[MARKER], include_stop_str_in_output=False)
        if not rows:
            log_sampling(sp, llm, "offline-small")
        outs = llm.generate(texts, sp, use_tqdm=False)
        n_self = n_clip = n_hand = 0
        per_group, lens = [], []
        for o in outs:
            k = 0
            for c in o.outputs:
                hand = (c.finish_reason == "stop" and c.stop_reason == MARKER)
                lens.append(len(c.token_ids))
                if hand:
                    k += 1; n_hand += 1
                else:
                    n_self += 1
                    n_clip += int(c.finish_reason == "length")
            per_group.append(k)
        g = np.array(per_group)
        n = args.num_generations
        row = {"temperature": T,
               "self_answers": n_self, "clipped": n_clip,
               "clip_rate_selfanswers": round(n_clip / max(1, n_self), 4),
               "handoff_rate": round(n_hand / (len(g) * n), 4),
               "mixed_group_rate": round(float(((g > 0) & (g < n)).mean()), 4),
               "never_handoff_groups": round(float((g == 0).mean()), 4),
               "always_handoff_groups": round(float((g == n).mean()), 4),
               "mean_completion_tokens": round(float(np.mean(lens)), 1)}
        rows.append(row)
        print(f"[PROBE] T={T}: clip {100*row['clip_rate_selfanswers']:.1f}% of "
              f"self-answers | mixed groups {100*row['mixed_group_rate']:.1f}% | "
              f"handoff {100*row['handoff_rate']:.1f}% | "
              f"mean len {row['mean_completion_tokens']:.0f}", flush=True)

    ok = [r for r in rows if r["clip_rate_selfanswers"] <= args.clip_max
          and r["mixed_group_rate"] >= args.mixed_min]
    if ok:
        pick = max(ok, key=lambda r: r["temperature"])
        why = (f"highest temperature with clip <= {100*args.clip_max:.0f}% and "
               f"mixed >= {100*args.mixed_min:.0f}%")
    else:
        pick = min(rows, key=lambda r: r["temperature"])
        why = ("NO temperature met both criteria; falling back to the lowest "
               "probed, as pre-specified")
    out = {"rows": rows, "chosen_temperature": pick["temperature"],
           "reason": why, "clip_max": args.clip_max,
           "mixed_min": args.mixed_min, "seed": SEED_PROBE,
           "n_prompts": len(draw), "num_generations": args.num_generations,
           "max_completion_length": args.max_completion_length}
    d = RUNS / "final4_probe.json"
    json.dump(out, open(d, "w"), indent=2)
    print(f"\n[CHOSEN] temperature = {pick['temperature']}  ({why})")
    print(f"[ALERT] final4 probe -> T={pick['temperature']} "
          f"clip {100*pick['clip_rate_selfanswers']:.1f}% "
          f"mixed {100*pick['mixed_group_rate']:.1f}%")
    print(f"  -> {d}")


if __name__ == "__main__":
    main()
