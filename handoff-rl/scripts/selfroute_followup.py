"""Stage 2: the big model handles the questions the small model handed off.

Variant A: the big model solves the original question from scratch, with the
           Week 1 big-alone setup (no system message).
Variant B: the big model continues from the small model's text up to, but not
           including, HANDOFF -- the same "continue the final message" assistant
           prefix used by the Week 1 handoff runs (no system message).

The big model never sees the self-routing system message; it is a plain solver,
exactly as in Week 1.
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selfroute_common import (
    BIG_MODEL, MAX_TOKENS, RAW, SPLITS, SPLIT_FILE, TEMPERATURE, build_llm,
    chat_prefix, guard_gpu, log_sampling_params, read_jsonl, write_jsonl,
)

CHUNK = 256
HANDOFF_RE = re.compile(r"\bHANDOFF\b")
SOLVE_RE = re.compile(r"\bSOLVE\b")
# text left after HANDOFF beyond this many non-space chars means the model did not
# stop when it said it would
TRAILING_SLACK = 20


def decide(text, variant):
    """Return (handoff, prefix_text, format_note) for one small-model output."""
    h = HANDOFF_RE.search(text)
    s = SOLVE_RE.search(text)
    if variant == "A":
        if h is None and s is None:
            return False, "", "no_marker"          # neither marker: treat as solved
        if h is not None and (s is None or h.start() < s.start()):
            return True, "", "ok"
        return False, "", "ok"
    # variant B
    if h is None:
        return False, "", "ok"
    prefix = text[: h.start()]
    trailing = HANDOFF_RE.sub("", text[h.start():], count=1).strip()
    note = "ok"
    if len(trailing) > TRAILING_SLACK:
        note = "did_not_stop"
    if not prefix.strip():
        note = "empty_prefix" if note == "ok" else note + "+empty_prefix"
    return True, prefix, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math"], required=True)
    ap.add_argument("--variant", choices=["A", "B"], required=True)
    ap.add_argument("--source-run", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--split-suffix", default="",
                    help="'_sub1200' selects the seeded fallback subsample")
    args = ap.parse_args()

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    qs = {r["id"]: r["question"] for r in read_jsonl(SPLITS / SPLIT_FILE[args.dataset].replace("_test", f"_test{args.split_suffix}"))}
    src = read_jsonl(RAW / f"{args.source_run}.jsonl")
    tok = AutoTokenizer.from_pretrained(BIG_MODEL)

    todo, notes = [], {}
    for r in src:
        handoff, prefix, note = decide(r["output"], args.variant)
        notes[note] = notes.get(note, 0) + 1
        if handoff:
            todo.append({"id": r["id"], "prefix": prefix, "note": note})
    print(f"[SETUP] source={args.source_run} variant={args.variant}", flush=True)
    print(f"[SETUP] handoffs {len(todo)} of {len(src)} "
          f"({100.0*len(todo)/len(src):.2f}%)", flush=True)
    print(f"[SETUP] format notes: {notes}", flush=True)

    if not todo:
        write_jsonl(RAW / f"{args.run_name}.jsonl", [])
        print(f"[DONE] {args.run_name}: no handoffs, nothing to run")
        print(f"[ALERT] {args.run_name} finished | 0 handoffs")
        return

    # A solves from scratch; B continues from the prefix. Neither sees a system message.
    prompts = [chat_prefix(tok, qs[t["id"]]) + (t["prefix"] if args.variant == "B" else "")
               for t in todo]

    llm = build_llm(BIG_MODEL)
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    log_sampling_params(sp, llm)
    print(f"[SETUP] first prompt (repr):\n{prompts[0]!r}", flush=True)

    out_path = RAW / f"{args.run_name}.jsonl"
    results, t0, total = [], time.time(), len(todo)
    print(f"[PROGRESS] done=0 total={total}", flush=True)
    for s in range(0, total, CHUNK):
        outs = llm.generate(prompts[s:s + CHUNK], sp, use_tqdm=False)
        for t, prompt, o in zip(todo[s:s + CHUNK], prompts[s:s + CHUNK], outs):
            c = o.outputs[0]
            results.append({
                "id": t["id"], "dataset": args.dataset, "variant": args.variant,
                "run_name": args.run_name, "model": BIG_MODEL,
                "format_note": t["note"], "prefix_text": t["prefix"],
                "prompt": prompt, "output": c.text,
                "big_tokens": len(c.token_ids), "gen_tokens": len(c.token_ids),
                "finish_reason": c.finish_reason,
            })
        write_jsonl(out_path, results)
        done, el = len(results), time.time() - t0
        print(f"[PROGRESS] done={done} total={total}", flush=True)
        print(f"[RATE] {done/el:.2f} q/s, elapsed {el/60:.1f} min", flush=True)

    wall = time.time() - t0
    mt = sum(r["big_tokens"] for r in results) / max(len(results), 1)
    print(f"[DONE] {args.run_name}: {len(results)} rows -> {out_path}")
    print(f"[DONE] wall {wall/60:.1f} min, mean big tokens {mt:.1f}")
    print(f"[ALERT] {args.run_name} finished | {len(results)} handoffs, "
          f"{wall/60:.1f} min")


if __name__ == "__main__":
    main()
