"""Accuracy against the weighted budget, for the stage 2 curve.

Stage 1 found that a 2,048-unit cap inverts the ordering of the three workers on
MATH, which is a claim about one budget. This joins the 1,024 and 4,096 runs to it
so the claim becomes a curve, and tests the two predictions in
prereg/PREREG_week5_stage2.md that the curve is for: whether the ordering
re-inverts as the budget grows, and whether the controller's edge over always-small
peaks in the middle rather than growing with budget.

    python scripts/budget_curve.py

Each budget is its own comparison batch. The controller-minus-small gap is paired
inside a budget, on the same ids, and never across budgets: two budgets are two
different question difficulties as far as a capped worker is concerned.

max_tokens stays 2,048 at every budget, so at 4,096 the cheap workers are bound by
the token cap rather than the budget and their curves saturate by construction. The
allowance column says what each worker could actually emit.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TABLES
from gateway import WEIGHTS
from gateway_compare import B, BOOT_SEED, interval

BUDGETS = (1024, 2048, 4096)
CONDITIONS = ("small", "medium", "large", "gw3", "conf3")
WORKER_OF = {"small": "small", "medium": "medium", "large": "large"}


def run_dir(runs, dataset, budget, condition):
    if budget == 2048:
        return runs / f"s1-{dataset}-{condition}"
    return runs / f"s2-{dataset}-b{budget}-{condition}"


def load(path):
    scored = path / "scored.jsonl"
    if not scored.exists():
        return None
    rows = {r["id"]: r for r in map(json.loads, scored.read_text().splitlines())}
    config = json.loads((path / "manifest.json").read_text())["config"]
    return rows, config["max_tokens"]


def allowance(condition, budget, max_tokens):
    """Tokens this condition's own worker could emit, cap or budget, whichever binds."""
    worker = WORKER_OF.get(condition)
    if worker is None:
        return None
    return min(max_tokens, budget // WEIGHTS[worker])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--tag", default="w5_s2")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args()

    rows, gaps = [], []
    for dataset in ("gsm8k", "math"):
        for budget in BUDGETS:
            loaded = {c: load(run_dir(args.runs, dataset, budget, c)) for c in CONDITIONS}
            present = {c: v[0] for c, v in loaded.items() if v is not None}
            caps = {c: v[1] for c, v in loaded.items() if v is not None}
            if not present:
                continue
            ids = sorted(set.intersection(*(set(v) for v in present.values())))
            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, len(ids), size=(B, len(ids)))

            right = {}
            for condition, scored in present.items():
                got = np.array([scored[i]["correct"] for i in ids], float)
                right[condition] = got
                lo, hi = interval(100.0 * got[idx].mean(axis=1))
                stops = Counter(scored[i]["stop_reason"] for i in ids)
                rows.append({
                    "dataset": dataset, "budget": budget, "condition": condition,
                    "n": len(ids),
                    "accuracy": round(100.0 * float(got.mean()), 2),
                    "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                    "mean_cost": round(float(np.mean(
                        [scored[i]["worker_cost"] for i in ids])), 1),
                    "own_worker_token_allowance": allowance(
                        condition, budget, caps[condition]),
                    "eos": stops["eos"], "budget_limit": stops["budget_limit"],
                    "token_limit": stops["token_limit"],
                    "mean_switches": round(float(np.mean(
                        [scored[i]["switches"] for i in ids])), 2),
                    "B": B, "boot_seed": BOOT_SEED,
                })

            if "small" in right:
                for condition in ("gw3", "conf3"):
                    if condition not in right:
                        continue
                    delta = right[condition] - right["small"]
                    lo, hi = interval(100.0 * delta[idx].mean(axis=1))
                    gaps.append({
                        "dataset": dataset, "budget": budget, "condition": condition,
                        "n": len(ids),
                        "gap_over_small": round(100.0 * float(delta.mean()), 2),
                        "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                        "resolved_at_05": bool(lo > 0 or hi < 0),
                        "B": B, "boot_seed": BOOT_SEED,
                    })

    if not rows:
        raise SystemExit("no budget curve runs found; run scripts/run_stage2.sh first")

    curve = pd.DataFrame(rows)
    curve.to_csv(args.out_dir / f"{args.tag}_budget_curve.csv", index=False)
    gap = pd.DataFrame(gaps)
    gap.to_csv(args.out_dir / f"{args.tag}_gap_over_small.csv", index=False)
    print(f"wrote {args.out_dir / f'{args.tag}_budget_curve.csv'}")
    print(f"wrote {args.out_dir / f'{args.tag}_gap_over_small.csv'}\n")

    for dataset, block in curve.groupby("dataset", sort=False):
        print(f"=== {dataset}: accuracy by budget ===")
        wide = block.pivot(index="condition", columns="budget", values="accuracy")
        cost = block.pivot(index="condition", columns="budget", values="mean_cost")
        order = [c for c in CONDITIONS if c in wide.index]
        header = "  ".join(f"{b:>14}" for b in wide.columns)
        print(f"  {'condition':12}{header}")
        for condition in order:
            cells = "  ".join(
                f"{wide.loc[condition, b]:6.1f} @{cost.loc[condition, b]:6.0f}"
                if pd.notna(wide.loc[condition, b]) else f"{'':>14}"
                for b in wide.columns)
            print(f"  {condition:12}{cells}")

        for b in wide.columns:
            ranked = [c for c in ("small", "medium", "large")
                      if c in wide.index and pd.notna(wide.loc[c, b])]
            if len(ranked) == 3:
                best = max(ranked, key=lambda c: wide.loc[c, b])
                shape = " > ".join(sorted(ranked, key=lambda c: -wide.loc[c, b]))
                print(f"    budget {b:5}: {shape}   (best single worker: {best})")

        block_gap = gap[gap.dataset == dataset]
        if not block_gap.empty:
            print("  gap over always-small, paired inside each budget:")
            for r in block_gap.itertuples():
                mark = "  resolved" if r.resolved_at_05 else ""
                print(f"    {r.condition:6} at {r.budget:5}  {r.gap_over_small:+6.2f} "
                      f"[{r.ci_low:+6.2f}, {r.ci_high:+6.2f}]{mark}")
        print()


if __name__ == "__main__":
    main()
