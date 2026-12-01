"""Step 4 selection: highest MATH DEV accuracy minus its own same-rate random.

Computed from the saved DEV evaluations so the choice is mechanical, not mine.
Ties go to the earlier step, as pre-registered.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import RUNS, read_jsonl

ARMS = [("0.1", "final4-lam0.1"), ("0.3", "final4-lam0.3"), ("1.0", "final4-lam1.0")]
STEPS = [25, 50, 75, 100]


def main():
    base = {r["id"]: r for r in read_jsonl(RUNS / "eval_base_math.jsonl")}
    big = {r["id"]: r for r in read_jsonl(RUNS / "devref_big_math_1000.jsonl")}
    ids = sorted(set(base) & set(big))
    sc = np.array([base[i]["correct"] for i in ids], float)
    bc = np.array([big[i]["correct"] for i in ids], float)
    out, table = [], []
    for lam, run in ARMS:
        best = None
        for st in STEPS:
            f = RUNS / f"eval_{run}-ckpt{st}_math.jsonl"
            if not f.exists():
                print(f"[warn] missing {f.name}"); continue
            m = {r["id"]: r for r in read_jsonl(f)}
            h = np.array([m[i]["handoff"] for i in ids], bool)
            corr = np.array([m[i]["correct"] for i in ids], float)
            r = float(h.mean())
            rnd = float(((1 - r) * sc + r * bc).mean())
            ex = 100 * (corr.mean() - rnd)
            table.append({"lambda": lam, "run": run, "step": st,
                          "handoff_rate_pct": round(100 * r, 2),
                          "accuracy": round(100 * float(corr.mean()), 2),
                          "same_rate_random": round(100 * rnd, 2),
                          "excess": round(ex, 3)})
            if best is None or ex > best["excess"] + 1e-9:
                best = table[-1]
        if best:
            out.append({"lambda": lam, "run": run, "step": best["step"],
                        "excess": best["excess"]})
    json.dump(out, open(RUNS / "final4_selected.json", "w"), indent=2)
    json.dump(table, open(RUNS / "final4_dev_table.json", "w"), indent=2)
    for r in table:
        mark = " <= selected" if any(
            s["run"] == r["run"] and s["step"] == r["step"] for s in out) else ""
        print(f"  lam {r['lambda']:>3} ckpt-{r['step']:<3d} handoff {r['handoff_rate_pct']:6.2f}%"
              f"  acc {r['accuracy']:6.2f}  random {r['same_rate_random']:6.2f}"
              f"  excess {r['excess']:+6.2f}{mark}")


if __name__ == "__main__":
    main()
