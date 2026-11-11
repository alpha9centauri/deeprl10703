"""Score a saved raw run with math-verify.

Reads results/baselines/raw/, writes results/baselines/scored/. Raw outputs are
never modified, so scoring can be rerun without touching the GPU. What is scored
is `full_answer`, the model's own answer text.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MAX_TOKENS, RAW, SCORED, read_jsonl, write_jsonl

from math_verify import parse, verify


def score_one(gold: str, answer: str):
    """Return (correct, note). A parse or verify failure is recorded, never silent."""
    try:
        g = parse("\\boxed{" + str(gold) + "}")
    except Exception as e:
        return False, f"gold_parse_error: {type(e).__name__}"
    try:
        p = parse(answer)
    except Exception as e:
        return False, f"pred_parse_error: {type(e).__name__}"
    if not p:
        return False, "no_answer_extracted"
    try:
        return bool(verify(g, p)), ""
    except Exception as e:
        return False, f"verify_error: {type(e).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()

    rows = read_jsonl(RAW / f"{args.run}.jsonl")
    notes = {}
    n_correct = 0
    for r in rows:
        correct, note = score_one(r["gold"], r["full_answer"])
        r["correct"] = correct
        r["score_note"] = note
        n_correct += correct
        if note:
            notes[note] = notes.get(note, 0) + 1
        r.pop("gen_token_ids", None)  # not needed downstream; keeps scored files small

    out = write_jsonl(SCORED / f"{args.run}.jsonl", rows)
    acc = 100.0 * n_correct / len(rows)
    print(f"{args.run}: {n_correct}/{len(rows)} correct = {acc:.2f}%")
    print(f"  -> {out}")
    if notes:
        print(f"  scoring notes: {notes}")
    trunc = sum(1 for r in rows if r.get("finish_reason") == "length")
    print(f"  hit the {MAX_TOKENS}-token cap: {trunc} "
          f"({100.0*trunc/len(rows):.1f}%)")


if __name__ == "__main__":
    main()
