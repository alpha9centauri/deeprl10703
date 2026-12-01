"""Stage 1: small-model runs on the Week 5 test split.

--variant none : plain run, no extra system message. Used for the small-alone and
                 big-alone reference runs on these questions (Week 1's references
                 cannot be reused: the Week 5 test split shares no question with
                 Week 1, by id or by text).
--variant A    : "decide up front" system message
--variant B    : "hand off any time" system message

Raw generations are saved before anything is scored.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selfroute_common import (
    BIG_MODEL, MAX_TOKENS, RAW, SMALL_MODEL, SPLITS, SPLIT_FILE, SYSTEM_A, SYSTEM_B,
    TEMPERATURE, build_llm, chat_prefix, guard_gpu, log_sampling_params, read_jsonl,
    write_jsonl,
)

CHUNK = 256
SYSTEM = {"none": None, "A": SYSTEM_A, "B": SYSTEM_B}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math"], required=True)
    ap.add_argument("--model", choices=["small", "big"], required=True)
    ap.add_argument("--variant", choices=["none", "A", "B"], required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--max-questions", type=int, default=None)
    ap.add_argument("--split-suffix", default="",
                    help="'_sub1200' selects the seeded fallback subsample")
    args = ap.parse_args()

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    model_id = SMALL_MODEL if args.model == "small" else BIG_MODEL
    rows = read_jsonl(SPLITS / SPLIT_FILE[args.dataset].replace("_test", f"_test{args.split_suffix}"))
    if args.max_questions:
        rows = rows[: args.max_questions]

    tok = AutoTokenizer.from_pretrained(model_id)
    system = SYSTEM[args.variant]
    prompts = [chat_prefix(tok, r["question"], system) for r in rows]
    print(f"[SETUP] model={model_id} variant={args.variant} n={len(rows)}", flush=True)
    print(f"[SETUP] system message: {system!r}", flush=True)

    llm = build_llm(model_id)
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    log_sampling_params(sp, llm)
    print(f"[SETUP] first prompt (repr):\n{prompts[0]!r}", flush=True)

    out_path = RAW / f"{args.run_name}.jsonl"
    results, t0, total = [], time.time(), len(rows)
    print(f"[PROGRESS] done=0 total={total}", flush=True)
    for s in range(0, total, CHUNK):
        outs = llm.generate(prompts[s:s + CHUNK], sp, use_tqdm=False)
        for r, prompt, o in zip(rows[s:s + CHUNK], prompts[s:s + CHUNK], outs):
            c = o.outputs[0]
            results.append({
                "id": r["id"], "dataset": args.dataset, "level": r.get("level"),
                "subject": r.get("subject"), "gold": r["gold"],
                "run_name": args.run_name, "variant": args.variant,
                "model": model_id, "prompt": prompt, "output": c.text,
                "full_answer": c.text, "gen_tokens": len(c.token_ids),
                "gen_token_ids": list(c.token_ids), "finish_reason": c.finish_reason,
            })
        write_jsonl(out_path, results)
        done, el = len(results), time.time() - t0
        print(f"[PROGRESS] done={done} total={total}", flush=True)
        print(f"[RATE] {done/el:.2f} q/s, elapsed {el/60:.1f} min, "
              f"eta {(total-done)/(done/el)/60:.1f} min", flush=True)

    wall = time.time() - t0
    mt = sum(r["gen_tokens"] for r in results) / max(len(results), 1)
    print(f"[DONE] {args.run_name}: {len(results)} rows -> {out_path}")
    print(f"[DONE] wall {wall/60:.1f} min, mean generated tokens {mt:.1f}")
    print(f"[ALERT] {args.run_name} finished | {len(results)} rows, "
          f"{wall/60:.1f} min, mean tokens {mt:.1f}")


if __name__ == "__main__":
    main()
