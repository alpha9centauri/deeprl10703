"""What the weighted budget costs each worker, on the stage 1 questions.

The stage 1 conditions run under a 2,048-unit weighted cap, which at 5 units per
large-worker token allows at most 409 of its tokens. The unbudgeted dev runs
answered the same questions with no cap, so pairing the two on the stage 1 ids
separates the worker's ability from what the budget takes away.

    python scripts/budget_effect.py

Paired on the ids, so the interval is a paired bootstrap. The two columns use
different cost accountings and are never plotted on one cost axis; this table
compares accuracy only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SCORED, TABLES, read_jsonl
from gateway_compare import B, BOOT_SEED, interval

WORKERS = ("small", "medium", "large")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--tag", default="w5_s1")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args()

    rows = []
    for dataset in ("gsm8k", "math"):
        keep = set(json.loads(Path(f"prereg/stage1_ids_{dataset}.json").read_text()))
        for worker in WORKERS:
            run = args.runs / f"s1-{dataset}-{worker}" / "scored.jsonl"
            if not run.exists():
                print(f"{dataset}/{worker}: no stage 1 run, skipping")
                continue
            plain = {r["id"]: bool(r["correct"])
                     for r in read_jsonl(SCORED / f"{worker}-{dataset}-dev.jsonl")
                     if r["id"] in keep}
            gated = {r["id"]: r for r in map(json.loads, run.read_text().splitlines())}
            ids = sorted(keep & plain.keys() & gated.keys())
            if len(ids) != len(keep):
                raise SystemExit(f"{dataset}/{worker}: {len(ids)} of {len(keep)} ids matched")

            free = np.array([plain[i] for i in ids], float)
            capped = np.array([bool(gated[i]["correct"]) for i in ids], float)
            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, len(ids), size=(B, len(ids)))
            lo, hi = interval(100.0 * (capped[idx].mean(axis=1) - free[idx].mean(axis=1)))
            stops = [gated[i].get("stop_reason") for i in ids]

            rows.append({
                "dataset": dataset, "worker": worker, "n": len(ids),
                "unbudgeted_accuracy": round(100.0 * float(free.mean()), 2),
                "budgeted_accuracy": round(100.0 * float(capped.mean()), 2),
                "diff": round(100.0 * float(capped.mean() - free.mean()), 2),
                "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                "real": bool(lo > 0 or hi < 0),
                "budget_limit": stops.count("budget_limit"),
                "token_limit": stops.count("token_limit"),
                "B": B, "boot_seed": BOOT_SEED,
            })

    if not rows:
        raise SystemExit("no stage 1 fixed-worker runs found")
    table = pd.DataFrame(rows)
    path = args.out_dir / f"{args.tag}_budget_effect.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path}\n")

    print("=== what the 2,048-unit weighted cap costs each worker ===")
    for r in rows:
        mark = "real" if r["real"] else "within noise"
        print(f"  {r['dataset']:6} {r['worker']:7} {r['unbudgeted_accuracy']:6.2f} uncapped "
              f"-> {r['budgeted_accuracy']:6.2f} capped  {r['diff']:+6.2f} "
              f"[{r['ci_low']:+6.2f}, {r['ci_high']:+6.2f}]  {mark}")
        print(f"         {'':7} stopped on budget {r['budget_limit']:3}/{r['n']}, "
              f"on the token cap {r['token_limit']:3}/{r['n']}")


if __name__ == "__main__":
    main()
