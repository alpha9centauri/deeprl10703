"""Score the self-routing runs and build the per-question outcome table.

For each question the final answer is:
  no handoff   -> the small model's own output
  variant A    -> the big model's from-scratch answer
  variant B    -> the small model's prefix + the big model's continuation

Writes results/scored/<tag>-<variant>-<dataset>.jsonl with one row per question:
handoff, correctness, small tokens, big tokens and cost.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selfroute_common import RAW, SCORED, read_jsonl, write_jsonl
from selfroute_followup import decide

from math_verify import parse, verify

C_BIG = 5.0


def score_one(gold, answer):
    try:
        g = parse("\\boxed{" + str(gold) + "}")
    except Exception as e:
        return False, f"gold_parse_error:{type(e).__name__}"
    try:
        p = parse(answer)
    except Exception as e:
        return False, f"pred_parse_error:{type(e).__name__}"
    if not p:
        return False, "no_answer_extracted"
    try:
        return bool(verify(g, p)), ""
    except Exception as e:
        return False, f"verify_error:{type(e).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="sr")
    ap.add_argument("--variant", choices=["A", "B", "none"], required=True)
    ap.add_argument("--dataset", choices=["gsm8k", "math"], required=True)
    args = ap.parse_args()

    if args.variant == "none":
        # reference run: small alone or big alone, nothing to combine
        name = args.tag
        rows = read_jsonl(RAW / f"{name}.jsonl")
        out = []
        for r in rows:
            ok, note = score_one(r["gold"], r["full_answer"])
            out.append({"id": r["id"], "dataset": r["dataset"], "gold": r["gold"],
                        "correct": ok, "score_note": note,
                        "gen_tokens": r["gen_tokens"],
                        "finish_reason": r["finish_reason"]})
        p = write_jsonl(SCORED / f"{name}.jsonl", out)
        acc = 100.0 * sum(r["correct"] for r in out) / len(out)
        print(f"{name}: {acc:.2f}%  n={len(out)}  mean tokens "
              f"{sum(r['gen_tokens'] for r in out)/len(out):.1f}  -> {p}")
        return

    base = f"{args.tag}-{args.variant}-{args.dataset}"
    small = read_jsonl(RAW / f"{base}.jsonl")
    fu_path = RAW / f"{args.tag}-{args.variant}fu-{args.dataset}.jsonl"
    fu = {r["id"]: r for r in read_jsonl(fu_path)} if fu_path.exists() else {}

    out, notes = [], {}
    for r in small:
        handoff, prefix, note = decide(r["output"], args.variant)
        notes[note] = notes.get(note, 0) + 1
        if handoff and r["id"] in fu:
            b = fu[r["id"]]
            answer = (prefix + b["output"]) if args.variant == "B" else b["output"]
            big_tokens = b["big_tokens"]
        else:
            if handoff and r["id"] not in fu:
                note = note + "+missing_followup"
            answer, big_tokens, handoff = r["full_answer"], 0, False if handoff else handoff
        ok, snote = score_one(r["gold"], answer)
        out.append({
            "id": r["id"], "dataset": args.dataset, "variant": args.variant,
            "gold": r["gold"], "handoff": bool(handoff), "format_note": note,
            "correct": ok, "score_note": snote,
            "small_tokens": r["gen_tokens"], "big_tokens": big_tokens,
            "cost": r["gen_tokens"] + C_BIG * big_tokens,
            "finish_reason": r["finish_reason"],
        })

    p = write_jsonl(SCORED / f"{base}.jsonl", out)
    n = len(out)
    hr = 100.0 * sum(r["handoff"] for r in out) / n
    acc = 100.0 * sum(r["correct"] for r in out) / n
    cost = sum(r["cost"] for r in out) / n
    print(f"{base}: handoff {hr:.2f}%  accuracy {acc:.2f}%  mean cost {cost:.1f}  n={n}")
    print(f"  format notes: {notes}")
    print(f"  -> {p}")


if __name__ == "__main__":
    main()
