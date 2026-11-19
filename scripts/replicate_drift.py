"""Paired drift between two runs of the same policy on the same questions.

PROTOCOL.md rule 7 holds every gateway margin against run-to-run drift, so drift
needs measuring rather than assuming. Each pair here is one policy run twice with
identical flags: the only thing that varies is the serving stack, so the difference
is the floor below which no margin on these questions means anything.

    python scripts/replicate_drift.py runs/s1-math-small=runs/s1c-math-small-rep

Flipped answers and differing token counts are reported beside the accuracy
difference, because a pair can agree on accuracy while disagreeing on most
questions, and that is a different situation from a stable run.

Both runs must cover the same ids, and a mismatch is refused.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TABLES
from gateway_compare import B, BOOT_SEED, interval


def load(run):
    path = Path(run) / "scored.jsonl"
    if not path.exists():
        raise SystemExit(f"{run}: no scored.jsonl")
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def mode(run):
    return json.loads((Path(run) / "manifest.json").read_text())["config"]["mode"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs", nargs="+", metavar="A=B",
                    help="two run directories of the same policy, separated by =")
    ap.add_argument("--tag", default="w5")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args()

    rows = []
    for spec in args.pairs:
        if "=" not in spec:
            raise SystemExit(f"{spec}: expected two run directories as A=B")
        first, second = spec.split("=", 1)
        a, b = load(first), load(second)
        if set(a) != set(b):
            raise SystemExit(f"{spec}: the two runs cover different ids")
        ids = sorted(a)

        right_a = np.array([a[i]["correct"] for i in ids], float)
        right_b = np.array([b[i]["correct"] for i in ids], float)
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, len(ids), size=(B, len(ids)))
        lo, hi = interval(100.0 * (right_b[idx] - right_a[idx]).mean(axis=1))

        flipped = int((right_a != right_b).sum())
        tokens = sum(a[i]["generated_tokens"] != b[i]["generated_tokens"] for i in ids)
        rows.append({
            "policy": Path(first).name, "replicate": Path(second).name, "n": len(ids),
            "accuracy_a": round(100.0 * float(right_a.mean()), 2),
            "accuracy_b": round(100.0 * float(right_b.mean()), 2),
            "diff": round(100.0 * float((right_b - right_a).mean()), 2),
            "ci_low": round(lo, 2), "ci_high": round(hi, 2),
            "resolved_at_05": bool(lo > 0 or hi < 0),
            "answers_flipped": flipped, "token_counts_differ": int(tokens),
            "cost_a": round(float(np.mean([a[i]["worker_cost"] for i in ids])), 1),
            "cost_b": round(float(np.mean([b[i]["worker_cost"] for i in ids])), 1),
            "mode": mode(first), "B": B, "boot_seed": BOOT_SEED,
        })

    table = pd.DataFrame(rows)
    path = args.out_dir / f"{args.tag}_replicate_drift.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path}\n")

    print("=== the same policy, run twice ===")
    for r in rows:
        mark = "  RESOLVED, and it is a false positive" if r["resolved_at_05"] else ""
        print(f"  {r['policy']:24} {r['accuracy_a']:6.2f} -> {r['accuracy_b']:6.2f}  "
              f"{r['diff']:+6.2f} [{r['ci_low']:+6.2f}, {r['ci_high']:+6.2f}]{mark}")
        print(f"  {'':24} {r['answers_flipped']:3} of {r['n']} answers flipped, "
              f"{r['token_counts_differ']:3} token counts differ, "
              f"cost {r['cost_a']:.0f} -> {r['cost_b']:.0f}")

    if len(rows) < 2:
        return
    sizes = np.array([abs(r["diff"]) for r in rows])
    resolved = [r for r in rows if r["resolved_at_05"]]
    cost_move = np.array([abs(r["cost_b"] - r["cost_a"]) / r["cost_a"] for r in rows])
    print(f"\n=== the drift floor, over {len(rows)} policies run twice ===")
    print(f"  mean absolute difference   {sizes.mean():.2f} points")
    print(f"  median                     {np.median(sizes):.2f}")
    print(f"  largest                    {sizes.max():.2f} "
          f"({max(rows, key=lambda r: abs(r['diff']))['policy']})")
    print(f"  called resolved at 0.05    {len(resolved)} of {len(rows)}"
          + (": " + ", ".join(r["policy"] for r in resolved) if resolved else ""))
    print(f"  mean cost movement         {100 * cost_move.mean():.1f}% of the bill")
    for name, group in (("fixed", [r for r in rows if r["mode"] == "fixed"]),
                        ("routed", [r for r in rows if r["mode"] != "fixed"])):
        if group:
            g = np.array([abs(r["cost_b"] - r["cost_a"]) / r["cost_a"] for r in group])
            a = np.array([abs(r["diff"]) for r in group])
            print(f"    {name:7} n={len(group)}  accuracy {a.mean():.2f} pt, "
                  f"cost {100 * g.mean():.1f}%")


if __name__ == "__main__":
    main()
