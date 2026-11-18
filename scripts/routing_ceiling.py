"""How much any one-worker-per-question policy could possibly win, on stage 1.

A routing number means nothing without the headroom above it. This reads the three
standalone budgeted runs and scores the policy that picks, per question, the
cheapest worker that gets it right. That is the ceiling for every policy choosing
one worker per question, including blind mixtures and initial-only routing, and it
is reached by no deployable policy because the choice uses the outcome.

    python scripts/routing_ceiling.py

Checkpoint policies are not bounded by it: switching mid-solution can assemble an
answer no single worker produced, so a checkpoint condition above the ceiling is a
finding rather than a bug. The unanimous rate is the other half of the picture, the
share of questions on which the choice cannot matter at all.

Cost is the budgeted gateway accounting and the oracle's own cost is selected on
outcomes, so it is a reference, never a deployable operating point.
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

WORKERS = ("small", "medium", "large")
ACCOUNTING = "weighted emitted worker tokens; excludes controller, prefill, and loading"


def load(run):
    path = run / "scored.jsonl"
    if not path.exists():
        return None
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--tag", default="w5_s1")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args()

    rows = []
    for dataset in ("gsm8k", "math"):
        standalone = {w: load(args.runs / f"s1-{dataset}-{w}") for w in WORKERS}
        if any(v is None for v in standalone.values()):
            print(f"{dataset}: needs all three standalone runs, skipping")
            continue
        ids = sorted(set.intersection(*(set(v) for v in standalone.values())))

        right = {w: np.array([standalone[w][i]["correct"] for i in ids], float)
                 for w in WORKERS}
        cost = {w: np.array([standalone[w][i]["worker_cost"] for i in ids], float)
                for w in WORKERS}
        stacked = np.vstack([right[w] for w in WORKERS])
        ceiling = stacked.max(axis=0)
        unanimous = stacked.min(axis=0)

        # among the workers that got it right, the cheapest; if none did, the cheapest
        picked = []
        for k, i in enumerate(ids):
            ok = [w for w in WORKERS if right[w][k]] or list(WORKERS)
            picked.append(min(ok, key=lambda w: cost[w][k]))
        oracle_cost = np.array([cost[w][k] for k, w in enumerate(picked)])

        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, len(ids), size=(B, len(ids)))
        lo, hi = interval(100.0 * ceiling[idx].mean(axis=1))

        base = {
            "dataset": dataset, "n": len(ids),
            "ceiling_accuracy": round(100.0 * float(ceiling.mean()), 2),
            "ceiling_ci_low": round(lo, 2), "ceiling_ci_high": round(hi, 2),
            "oracle_mean_cost": round(float(oracle_cost.mean()), 1),
            "unanimous_rate": round(float(unanimous.mean()), 2),
            "none_right_rate": round(1.0 - float(ceiling.mean()), 2),
            "cost_accounting": ACCOUNTING, "B": B, "boot_seed": BOOT_SEED,
        }
        for w in WORKERS:
            base[f"oracle_picks_{w}"] = picked.count(w)

        # headroom over every condition that answered the same questions
        for run in sorted(args.runs.glob(f"s1-{dataset}-*")):
            scored = load(run)
            if scored is None or set(scored) != set(ids):
                continue
            got = np.array([scored[i]["correct"] for i in ids], float)
            spent = np.array([scored[i]["worker_cost"] for i in ids], float)
            glo, ghi = interval(100.0 * (ceiling[idx] - got[idx]).mean(axis=1))
            gap = 100.0 * float((ceiling - got).mean())
            floor = 100.0 * float(right["small"].mean())
            available = 100.0 * float(ceiling.mean()) - floor
            rows.append({
                **base, "condition": run.name,
                "accuracy": round(100.0 * float(got.mean()), 2),
                "mean_cost": round(float(spent.mean()), 1),
                "headroom": round(gap, 2),
                "headroom_ci_low": round(glo, 2), "headroom_ci_high": round(ghi, 2),
                "share_of_gap_captured": (
                    round((100.0 * float(got.mean()) - floor) / available, 3)
                    if available > 0 else None),
            })

    if not rows:
        raise SystemExit("no stage 1 standalone runs found")
    table = pd.DataFrame(rows)
    path = args.out_dir / f"{args.tag}_routing_ceiling.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path}\n")

    for dataset, block in table.groupby("dataset", sort=False):
        head = block.iloc[0]
        print(f"=== {dataset}: the one-worker-per-question ceiling ===")
        print(f"  ceiling          {head['ceiling_accuracy']:5.1f} "
              f"[{head['ceiling_ci_low']:.1f}, {head['ceiling_ci_high']:.1f}] "
              f"at an oracle cost of {head['oracle_mean_cost']:.0f}")
        print(f"  picks            " + "  ".join(
            f"{w} {head[f'oracle_picks_{w}']}" for w in WORKERS))
        print(f"  unanimous        {head['unanimous_rate']:.2f} of questions, "
              f"no worker right on {head['none_right_rate']:.2f}")
        for r in block.itertuples():
            share = "" if r.share_of_gap_captured is None else \
                f"  captures {r.share_of_gap_captured:+.2f} of the gap above small"
            print(f"    {r.condition:24} {r.accuracy:5.1f} @ {r.mean_cost:6.0f}  "
                  f"headroom {r.headroom:+6.2f} "
                  f"[{r.headroom_ci_low:+6.2f}, {r.headroom_ci_high:+6.2f}]{share}")
        print()


if __name__ == "__main__":
    main()
