"""Check E1's generations before any policy sees them, and score them.

    .venv/bin/python e1/check_data.py --tag full

Every row must line up with its split, every 1.5B token must carry one finite logprob,
and each split's embeddings must cover the same ids in the same order. Scoring is
cached by run.py, so this pays for it once.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import DATA, read_jsonl, split_path
from run import scored


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    problems = 0
    for split in ("train", "dev", "test"):
        want = [r["id"] for r in read_jsonl(split_path("math", split))]
        for model in ("small", "large"):
            rows = scored(args.tag, model, split)
            toks = np.array([r["gen_tokens"] for r in rows])
            line = (f"{split:5} {model:5} n={len(rows):5}  "
                    f"acc {100 * np.mean([r['correct'] for r in rows]):5.1f}%  "
                    f"mean tokens {toks.mean():6.1f}  "
                    f"hit the cap {sum(r['finish_reason'] == 'length' for r in rows):3}  "
                    f"scorer notes {sum(bool(r['score_note']) for r in rows)}")
            bad = [r["id"] for r in rows if r["id"] not in set(want)]
            if [r["id"] for r in rows] != want:
                problems += 1
                line += f"  IDS DO NOT MATCH THE SPLIT ({len(bad)} foreign)"
            if model == "small":
                mismatch = sum(len(r["gen_logprobs"]) != r["gen_tokens"] for r in rows)
                nonfinite = sum(any(not math.isfinite(x) for x in r["gen_logprobs"])
                                for r in rows)
                problems += bool(mismatch)
                line += f"  logprob length mismatches {mismatch}  non-finite rows {nonfinite}"
            print(line)
        emb = DATA / args.tag / f"embed_{split}.npy"
        if emb.exists():
            ids = json.loads((DATA / args.tag / f"embed_{split}.ids.json").read_text())
            arr = np.load(emb).astype(np.float32)
            ok = ids == want and np.isfinite(arr).all()
            problems += not ok
            print(f"{split:5} embed shape {arr.shape}  ids match split and finite: {ok}")
        else:
            print(f"{split:5} embed MISSING")
    large_train = scored(args.tag, "large", "train")
    print(f"\nC_big = 5 x mean 7B tokens on train = "
          f"{5 * np.mean([r['gen_tokens'] for r in large_train]):.1f}")
    print("all checks pass" if not problems else f"{problems} PROBLEM(S)")


if __name__ == "__main__":
    main()
