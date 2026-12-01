"""Secondary, exploratory follow-up on the existing MATH TEST outputs. CPU only.

Three questions, none of them pre-registered, all reported as exploratory:

1. Does R-immediate — the warm-up, before any GRPO — beat its own same-rate
   random line?
2. Do the two GRPO checkpoints beat R-immediate, and does GRPO add anything
   *beyond* the warm-up? The direct comparison confounds that with spending
   more, so the honest version is a difference-in-differences: each system's
   excess over its OWN same-rate random line, differenced. That asks whether
   GRPO improved the routing rather than just bought more 7B.
3. For completeness the literal reading is also given — each checkpoint against
   the random line at R-IMMEDIATE's rate — but it is not cost-matched and is
   labelled accordingly.

Every interval is a paired bootstrap, B = 10,000, on the same resample indices
so the three systems are compared on identical draws.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, ROOT, RUNS, TABLES, load_split, read_jsonl

B_BOOT, SEED = 10_000, 20261125
SCORED = ROOT / "results" / "scored"
SYS = [("R-immediate", "rimmediate"), ("runA ckpt100", "runA-ckpt100"),
       ("runD ckpt25", "runD-ckpt25")]


def ci(x):
    return float(x.mean()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def pval(d):
    p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    return float(min(1.0, max(p, 1.0 / B_BOOT)))


def main():
    ds = "math"
    small = {r["id"]: r for r in read_jsonl(SCORED / f"sr-refsmall-{ds}.jsonl")}
    big = {r["id"]: r for r in read_jsonl(SCORED / f"sr-refbig-{ds}.jsonl")}
    ids = [r["id"] for r in load_split(ds, "test")
           if r["id"] in small and r["id"] in big]
    sc = np.array([bool(small[i]["correct"]) for i in ids], float)
    st = np.array([small[i]["gen_tokens"] for i in ids], float)
    bc = np.array([bool(big[i]["correct"]) for i in ids], float)
    bt = np.array([big[i]["gen_tokens"] for i in ids], float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), size=(B_BOOT, len(ids)))

    S = {}
    for label, run in SYS:
        m = {r["id"]: r for r in read_jsonl(RUNS / f"test_{run}_{ds}.jsonl")}
        corr = np.array([m[i]["correct"] for i in ids], float)
        cost = np.array([m[i]["cost"] for i in ids], float)
        r = float(np.mean([m[i]["handoff"] for i in ids]))
        S[label] = dict(corr=corr, cost=cost, rate=r,
                        rnd_c=(1 - r) * sc + r * bc,
                        rnd_k=st + r * bt * C_BIG_BIG)

    rows = []
    # 1 & the same for the two checkpoints: each vs its OWN same-rate random
    for label in S:
        A = S[label]
        da = (A["corr"][idx].mean(1) - A["rnd_c"][idx].mean(1)) * 100
        dk = A["cost"][idx].mean(1) - A["rnd_k"][idx].mean(1)
        m_, lo, hi = ci(da); mk, lk, hk = ci(dk)
        rows.append({"kind": "vs its own same-rate random", "system": label,
                     "rate_pct": round(100 * A["rate"], 2),
                     "d_accuracy": round(m_, 3), "lo95": round(lo, 3),
                     "hi95": round(hi, 3), "p": round(pval(da), 5),
                     "d_cost": round(mk, 1), "cost_lo95": round(lk, 1),
                     "cost_hi95": round(hk, 1)})

    # 2a: each checkpoint vs R-immediate directly
    R = S["R-immediate"]
    for label in ("runA ckpt100", "runD ckpt25"):
        A = S[label]
        da = (A["corr"][idx].mean(1) - R["corr"][idx].mean(1)) * 100
        dk = A["cost"][idx].mean(1) - R["cost"][idx].mean(1)
        m_, lo, hi = ci(da); mk, lk, hk = ci(dk)
        rows.append({"kind": "vs R-immediate (direct)", "system": label,
                     "rate_pct": round(100 * A["rate"], 2),
                     "d_accuracy": round(m_, 3), "lo95": round(lo, 3),
                     "hi95": round(hi, 3), "p": round(pval(da), 5),
                     "d_cost": round(mk, 1), "cost_lo95": round(lk, 1),
                     "cost_hi95": round(hk, 1)})

    # 2b: difference-in-differences -- excess over own random, differenced.
    # This is the one that asks whether GRPO improved ROUTING rather than just
    # moving further along the random line.
    exR = (R["corr"][idx].mean(1) - R["rnd_c"][idx].mean(1)) * 100
    for label in ("runA ckpt100", "runD ckpt25"):
        A = S[label]
        exA = (A["corr"][idx].mean(1) - A["rnd_c"][idx].mean(1)) * 100
        d = exA - exR
        m_, lo, hi = ci(d)
        rows.append({"kind": "excess-over-random vs R-immediate's (diff-in-diff)",
                     "system": label, "rate_pct": round(100 * A["rate"], 2),
                     "d_accuracy": round(m_, 3), "lo95": round(lo, 3),
                     "hi95": round(hi, 3), "p": round(pval(d), 5),
                     "d_cost": None, "cost_lo95": None, "cost_hi95": None})

    # 2c: the literal reading -- vs random at R-IMMEDIATE's rate. Not cost
    # matched: the checkpoints run at 27-29% and R-immediate at 11.8%.
    for label in ("runA ckpt100", "runD ckpt25"):
        A = S[label]
        da = (A["corr"][idx].mean(1) - R["rnd_c"][idx].mean(1)) * 100
        dk = A["cost"][idx].mean(1) - R["rnd_k"][idx].mean(1)
        m_, lo, hi = ci(da); mk, lk, hk = ci(dk)
        rows.append({"kind": "vs random at R-immediate's rate (NOT cost-matched)",
                     "system": label, "rate_pct": round(100 * A["rate"], 2),
                     "d_accuracy": round(m_, 3), "lo95": round(lo, 3),
                     "hi95": round(hi, 3), "p": round(pval(da), 5),
                     "d_cost": round(mk, 1), "cost_lo95": round(lk, 1),
                     "cost_hi95": round(hk, 1)})

    df = pd.DataFrame(rows)
    df.insert(0, "status", "secondary / exploratory, not pre-registered")
    df.to_csv(TABLES / "test_followup.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.drop(columns=["status"]).to_string(index=False))
    print(f"\nwrote {TABLES/'test_followup.csv'}")


if __name__ == "__main__":
    main()
