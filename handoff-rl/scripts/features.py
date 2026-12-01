"""Week 2 step 4: router features for the WEEK 1 small-model outputs.

Per the pre-registration amendment, the log-probs come from scoring those outputs
(results/raw/small-w1-scored-*.jsonl), not from the step 3 rerun, so the features,
small-model correctness and the handoff results all describe the same text.

Nothing here looks at whether an answer was right; correctness is the target the
routers are later scored against, never an input.

Features per question:
  a  mean_logprob        mean log-prob over all generated tokens
  b  min_logprob         minimum token log-prob
  c  boxed_mean_logprob  mean log-prob of the tokens inside the final \\boxed{...}
  d  gen_tokens          number of generated tokens
  e  has_boxed           1 if a non-empty \\boxed{...} exists, else 0
  f  hit_cap             1 if the output stopped at the 2048-token cap, else 0
  g  question_tokens     number of tokens in the question text

Where there is no box or the box is empty, (c) is set to the lowest value seen on
that dataset and (e) to 0, as pre-registered.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASETS, RAW, ROOT, SMALL_MODEL, read_jsonl

FEATURES = ROOT / "results" / "features"


def token_offsets(tok, ids, text):
    """Character offset of each generated token in the decoded text.

    Decoding tokens one at a time is a single batch call and is exact for this
    tokenizer on ASCII maths text; when the pieces do not reassemble into the
    decoded output, that question falls back to incremental decoding.
    """
    pieces = tok.batch_decode([[i] for i in ids])
    if "".join(pieces) != text:
        pieces, prev = [], ""
        for k in range(len(ids)):
            cur = tok.decode(ids[: k + 1])
            pieces.append(cur[len(prev):])
            prev = cur
    offs, pos = [], 0
    for p in pieces:
        offs.append((pos, pos + len(p)))
        pos += len(p)
    return offs


def boxed_span(text):
    """Character span of the contents of the final \\boxed{...}, or None."""
    marker = "\\boxed{"
    i = text.rfind(marker)
    if i < 0:
        return None
    start = i + len(marker)
    depth = 1
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return (start, j)
    return None  # unbalanced braces: treated as no box


def build(ds, tok, questions):
    rows = read_jsonl(RAW / f"small-{ds}.jsonl")
    scored = {r["id"]: r for r in read_jsonl(RAW / f"small-w1-scored-{ds}.jsonl")}
    for r in rows:
        sc = scored[r["id"]]
        assert sc["n_out"] == len(r["gen_token_ids"]), f"{r['id']}: token count mismatch"
        r["gen_logprobs"] = sc["gen_logprobs"]
    out, notes = [], {"no_box": 0, "empty_box": 0, "slow_path": 0, "missing_lp": 0}
    for r in rows:
        ids, lps, text = r["gen_token_ids"], r["gen_logprobs"], r["output"]
        vals = [x for x in lps if x is not None]
        if len(vals) != len(lps):
            notes["missing_lp"] += 1
        rec = {
            "id": r["id"],
            "mean_logprob": float(sum(vals) / len(vals)) if vals else 0.0,
            "min_logprob": float(min(vals)) if vals else 0.0,
            "gen_tokens": r["gen_tokens"],
            "hit_cap": int(r["finish_reason"] == "length"),
            "question_tokens": len(tok(questions[r["id"]],
                                       add_special_tokens=False)["input_ids"]),
        }
        span = boxed_span(text)
        if span is None:
            notes["no_box"] += 1
            rec["boxed_mean_logprob"], rec["has_boxed"] = None, 0
        elif span[1] <= span[0]:
            notes["empty_box"] += 1
            rec["boxed_mean_logprob"], rec["has_boxed"] = None, 0
        else:
            offs = token_offsets(tok, ids, text)
            sel = [lps[k] for k, (s, e) in enumerate(offs)
                   if lps[k] is not None and s < span[1] and e > span[0]]
            if sel:
                rec["boxed_mean_logprob"], rec["has_boxed"] = float(sum(sel) / len(sel)), 1
            else:
                notes["empty_box"] += 1
                rec["boxed_mean_logprob"], rec["has_boxed"] = None, 0
        out.append(rec)

    df = pd.DataFrame(out)
    lowest = df["boxed_mean_logprob"].min()
    df["boxed_mean_logprob"] = df["boxed_mean_logprob"].fillna(lowest)
    return df, notes, lowest


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    FEATURES.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        src = "gsm8k_test.jsonl" if ds == "gsm8k" else "math500_test.jsonl"
        questions = {r["id"]: r["question"] for r in read_jsonl(ROOT / "data" / src)}
        df, notes, lowest = build(ds, tok, questions)
        p = FEATURES / f"{ds}.csv"
        df.to_csv(p, index=False)
        print(f"{ds}: {len(df)} rows -> {p}")
        print(f"  notes: {notes}; lowest boxed_mean_logprob used as fill: {lowest:.4f}")
        print(f"  has_boxed=1: {int(df.has_boxed.sum())} / {len(df)}")


if __name__ == "__main__":
    main()
