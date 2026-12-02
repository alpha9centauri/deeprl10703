"""Score checkpoint evaluations from modal_train.evaluate against E1's cached 7B answers.

    .venv/bin/modal volume get rl-coop-deep evals data/deep/ --force
    .venv/bin/python deep/score_eval.py

A handoff is scored by the 7B's cached greedy answer and costs the tokens written before
the marker plus five times the 7B's tokens; an answer of its own is scored by math-verify
and costs its tokens. That is E1's accounting, so every number here sits on E1's scale.
Blocked evaluations, for E5, count only solo accuracy.

Writes results/full/deep_checkpoints.csv: one row per run, split and checkpoint, with
accuracy, cost, handoff rate, mid-solution share and reward at lambda 0.1, 0.3 and 1.0.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATA, RESULTS, read_jsonl, score_one, split_path

C_BIG = 3101.376
LAMBDAS = (0.1, 0.3, 1.0)


def _score(args):
    gold, text = args
    return score_one(gold, text)[0]


def score_file(path, split, gold, level, large):
    rows = read_jsonl(path)
    own = [r for r in rows if not r["handoff"]]
    with ProcessPoolExecutor() as pool:
        verdicts = dict(zip((r["id"] for r in own),
                            pool.map(_score, [(gold[r["id"]], r["output"]) for r in own],
                                     chunksize=64)))
    out = []
    for r in rows:
        if r["handoff"]:
            big = large[r["id"]]
            correct, cost = big["correct"], r["tokens_written"] + 5 * big["gen_tokens"]
        else:
            correct, cost = verdicts[r["id"]], r["tokens_written"]
        out.append({"id": r["id"], "level": level[r["id"]], "handoff": r["handoff"],
                    "tokens_before_handoff": r["tokens_written"] if r["handoff"] else None,
                    "correct": float(correct), "cost": float(cost)})
    return pd.DataFrame(out)


def summarize(df):
    hand = df.handoff.astype(bool)
    mid = hand & (df.tokens_before_handoff.fillna(0) > 0)
    row = {"n": len(df), "accuracy": 100 * df.correct.mean(), "mean_cost": df.cost.mean(),
           "handoff_rate": hand.mean(),
           "mid_solution_share": mid.sum() / max(1, hand.sum()),
           "median_tokens_before_mid_handoff": float(df.tokens_before_handoff[mid].median())
           if mid.any() else None}
    for lam in LAMBDAS:
        row[f"reward_{lam}"] = float((df.correct - lam * df.cost / C_BIG).mean())
    for lv in sorted(df.level.unique()):
        row[f"acc_level_{lv}"] = 100 * df.correct[df.level == lv].mean()
    return row


def main():
    root = DATA / "deep" / "evals"
    rows = []
    for split in ("dev", "test"):
        qs = {r["id"]: r for r in read_jsonl(split_path("math", split))}
        gold = {i: r["gold"] for i, r in qs.items()}
        level = {i: int(str(r.get("level") or "Level 0").split()[-1]) for i, r in qs.items()}
        large = {r["id"]: r for r in read_jsonl(DATA / "full" / f"scored_large_{split}.jsonl")}
        for run_dir in sorted(root.glob("*")):
            for tag in (split, f"{split}_blocked"):
                for f in sorted((run_dir / tag).glob("*.jsonl")):
                    df = score_file(f, split, gold, level, large)
                    rows.append({"run": run_dir.name, "split": split,
                                 "blocked": tag.endswith("blocked"), "checkpoint": f.stem,
                                 **summarize(df)})
    if not rows:
        raise SystemExit(f"no evaluations under {root}; pull them from the volume first")
    table = pd.DataFrame(rows)
    out = RESULTS / "full" / "deep_checkpoints.csv"
    table.to_csv(out, index=False)
    cols = ["run", "split", "blocked", "checkpoint", "accuracy", "mean_cost", "handoff_rate",
            "mid_solution_share", "reward_0.3"]
    print(table[cols].round(3).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
