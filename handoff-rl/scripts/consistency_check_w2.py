"""Week 2 amended consistency check, replacing the 97% identical-text gate.

Gate: re-tokenising each Week 1 output must reproduce the Week 1 recorded token
count, so the scored log-probs line up with the right tokens. Below 99% on either
dataset the week stops.

Also reported (not a gate): the share of Week 1 output tokens whose scored log-prob
belongs to the highest-probability token at that position. For greedy output that
should be close to 100%.

Note on alignment: score_w1_logprobs.py builds its prompt from token ids - the chat
prefix's ids followed by Week 1's recorded gen_token_ids - so the log-probs are
aligned to the recorded tokens by construction. The re-tokenisation check below is
therefore an independent confirmation that the recorded ids really are what the
output text tokenises to, not the mechanism the alignment relies on.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASETS, RAW, SMALL_MODEL, TABLES, read_jsonl

GATE = 99.0


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    specials = set(tok.all_special_ids)
    ok, rows = True, []
    for ds in DATASETS:
        w1 = {r["id"]: r for r in read_jsonl(RAW / f"small-{ds}.jsonl")}
        sc = {r["id"]: r for r in read_jsonl(RAW / f"small-w1-scored-{ds}.jsonl")}
        missing = set(w1) - set(sc)
        n = len(w1)
        # gen_tokens counts every token vLLM emitted, including the trailing
        # <|im_end|> that stops generation; `output` is detokenised with
        # skip_special_tokens, so that token is not in the text. Comparing the two
        # directly is off by one on every finished answer, so the special tokens at
        # the end are stripped before comparing.
        match = exact = 0
        for k, r in w1.items():
            ids = list(r["gen_token_ids"])
            while ids and ids[-1] in specials:
                ids.pop()
            retok = tok(r["output"], add_special_tokens=False)["input_ids"]
            if len(retok) == len(ids):
                match += 1
            if retok == ids:
                exact += 1
        pct = 100.0 * match / n
        pct_exact = 100.0 * exact / n
        ranks = [x for k in sc for x in sc[k]["gen_ranks"]]
        top1 = 100.0 * sum(1 for x in ranks if x == 1) / max(len(ranks), 1)
        none_lp = sum(1 for k in sc for x in sc[k]["gen_logprobs"] if x is None)
        passed = pct >= GATE
        ok &= passed
        rows.append({"dataset": ds, "n": n, "retokenise_count_match_pct": round(pct, 2),
                     "retokenise_exact_ids_match_pct": round(pct_exact, 2),
                     "scored_rows": len(sc), "missing_rows": len(missing),
                     "tokens_scored": len(ranks), "rank1_share_pct": round(top1, 2),
                     "logprobs_missing": none_lp, "gate_pass": passed})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "w2_logprob_alignment.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nCONSISTENCY CHECK: {'PASSED' if ok else 'FAILED'} "
          f"(gate: re-tokenised count matches on >= {GATE}%)")
    print(f"wrote {TABLES/'w2_logprob_alignment.csv'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
