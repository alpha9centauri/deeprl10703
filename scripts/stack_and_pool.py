"""Why the new splits score higher than Week 1: the stack or the question pool.

The new-split accuracies came in well above Week 1's, past the bound the GSM8K pool
check pre-registered. Two things changed at once, so the gap is split in two:

  stack  re-run the Week 1 question set on the current stack (vllm 0.21.0 with
         generation_config="vllm"). Same questions, so this is paired.
  pool   compare the new split against that re-run. Same stack, disjoint
         questions, so this is unpaired.

    python scripts/stack_and_pool.py --split dev

Needs the <model>-<dataset>-canonical-restack runs. modal_gen.py --input-path makes
them without touching the frozen Week 1 outputs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SCORED, TABLES, read_jsonl
from gateway_compare import B, BOOT_SEED, interval

Z = 1.959964
# new-split run, canonical re-run on the current stack, frozen Week 1 run
TRIPLES = [
    ("gsm8k", "small", "small-gsm8k-dev", "small-gsm8k-canonical-restack", "small-gsm8k"),
    ("gsm8k", "large", "large-gsm8k-dev", "large-gsm8k-canonical-restack", "big-gsm8k"),
    ("math", "small", "small-math-dev", "small-math500-canonical-restack", "small-math500"),
    ("math", "large", "large-math-dev", "large-math500-canonical-restack", "big-math500"),
]


def correctness(run):
    path = SCORED / f"{run}.jsonl"
    if not path.exists():
        return None
    rows = sorted(read_jsonl(path), key=lambda r: r["id"])
    return [r["id"] for r in rows], np.array([bool(r["correct"]) for r in rows], float)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="w5")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args()

    rows = []
    for dataset, model, new_run, restack_run, week1_run in TRIPLES:
        new = correctness(new_run)
        restack = correctness(restack_run)
        week1 = correctness(week1_run)
        if not (new and restack and week1):
            missing = [r for r, v in ((new_run, new), (restack_run, restack),
                                      (week1_run, week1)) if not v]
            print(f"{dataset}/{model}: skipping, no scored run for {missing}")
            continue
        if restack[0] != week1[0]:
            raise SystemExit(f"{restack_run} and {week1_run} must be the same questions")

        n_can = len(restack[1])
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n_can, size=(B, n_can))
        stack = 100.0 * (restack[1][idx].mean(axis=1) - week1[1][idx].mean(axis=1))
        lo, hi = interval(stack)

        p_new, n_new = float(new[1].mean()), len(new[1])
        p_can = float(restack[1].mean())
        pool_se = 100.0 * np.sqrt(p_new * (1 - p_new) / n_new + p_can * (1 - p_can) / n_can)

        rows.append({
            "dataset": dataset, "model": model, "split": args.split,
            "week1_accuracy": round(100.0 * float(week1[1].mean()), 2),
            "canonical_restack_accuracy": round(100.0 * p_can, 2),
            "canonical_n": n_can,
            "stack_effect": round(100.0 * (p_can - float(week1[1].mean())), 2),
            "stack_ci_low": round(lo, 2), "stack_ci_high": round(hi, 2),
            "stack_effect_real": bool(lo > 0 or hi < 0),
            "new_split_accuracy": round(100.0 * p_new, 2), "new_split_n": n_new,
            "pool_effect": round(100.0 * (p_new - p_can), 2),
            "pool_se": round(float(pool_se), 2),
            "pool_bound_95": round(float(Z * pool_se), 2),
            "pool_effect_real": bool(abs(100.0 * (p_new - p_can)) > Z * pool_se),
            "total_vs_week1": round(100.0 * (p_new - float(week1[1].mean())), 2),
            "B": B, "boot_seed": BOOT_SEED,
        })

    if not rows:
        raise SystemExit("no complete triples; generate the canonical re-runs first")

    path = args.out_dir / f"{args.tag}_stack_vs_pool.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path}\n")

    print("=== splitting the gap against Week 1 ===")
    print("    stack is paired on the Week 1 questions; pool is unpaired across "
          "disjoint sets at one stack")
    for r in rows:
        s = "real" if r["stack_effect_real"] else "within noise"
        p = "real" if r["pool_effect_real"] else "within noise"
        print(f"\n  {r['dataset']} / {r['model']}  total {r['total_vs_week1']:+6.2f} "
              f"against Week 1's {r['week1_accuracy']:.2f}")
        print(f"    stack {r['stack_effect']:+6.2f}  [{r['stack_ci_low']:+5.2f}, "
              f"{r['stack_ci_high']:+5.2f}]  {s}  "
              f"(same {r['canonical_n']} questions, new stack scores "
              f"{r['canonical_restack_accuracy']:.2f})")
        print(f"    pool  {r['pool_effect']:+6.2f}  +/-{r['pool_bound_95']:5.2f}  {p}  "
              f"(new split scores {r['new_split_accuracy']:.2f} on "
              f"{r['new_split_n']} questions)")


if __name__ == "__main__":
    main()
