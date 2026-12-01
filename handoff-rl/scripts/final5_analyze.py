"""final5 DEV tables and the pre-registered verdict. CPU only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import RUNS, TABLES, read_jsonl

ARMS = [("0.1", "final5-lam0.1"), ("1.0", "final5-lam1.0")]
REF  = [("0.1", "final4-lam0.1"), ("1.0", "final4-lam1.0")]   # dapo comparison
GAP_MIN = 20.0


def rows_for(arms, tag):
    out = []
    for ds in ("math", "gsm8k"):
        base = {r["id"]: r for r in read_jsonl(RUNS / f"eval_base_{ds}.jsonl")}
        big = {r["id"]: r for r in read_jsonl(RUNS / f"devref_big_{ds}_1000.jsonl")}
        ids = sorted(set(base) & set(big))
        sc = np.array([base[i]["correct"] for i in ids], float)
        bc = np.array([big[i]["correct"] for i in ids], float)
        for lam, run in arms:
            for st in (25, 50, 75, 100):
                f = RUNS / f"eval_{run}-ckpt{st}_math.jsonl" if ds == "math" else \
                    RUNS / f"eval_{run}-ckpt{st}_{ds}.jsonl"
                if not f.exists():
                    continue
                m = {r["id"]: r for r in read_jsonl(f)}
                h = np.array([m[i]["handoff"] for i in ids], bool)
                c = np.array([m[i]["correct"] for i in ids], float)
                k = np.array([m[i]["cost"] for i in ids], float)
                r = float(h.mean())
                rnd = float(((1 - r) * sc + r * bc).mean())
                out.append({"phase": tag, "loss_type": "grpo" if tag == "final5" else "dapo",
                            "lambda": lam, "step": st, "dataset": ds,
                            "handoff_rate_pct": round(100 * r, 2),
                            "accuracy": round(100 * float(c.mean()), 2),
                            "mean_cost": round(float(k.mean()), 1),
                            "same_rate_random": round(100 * rnd, 2),
                            "excess_over_random": round(100 * (c.mean() - rnd), 3),
                            "n": len(ids)})
    return out


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows_for(ARMS, "final5") + rows_for(REF, "final4"))
    df.to_csv(TABLES / "final5_dev.csv", index=False)
    M = df[df.dataset == "math"]
    pd.set_option("display.width", 200)
    print(M.to_string(index=False)); print()

    verdict = {"criterion": f"handoff(lam=1.0) lower than handoff(lam=0.1) by >= {GAP_MIN} "
                            "points on MATH DEV at BOTH ckpt-25 and ckpt-50",
               "checkpoints": {}, "result": None, "notes": []}
    ok = True
    for st in (25, 50):
        a = M[(M.phase == "final5") & (M["lambda"] == "0.1") & (M.step == st)]
        b = M[(M.phase == "final5") & (M["lambda"] == "1.0") & (M.step == st)]
        if a.empty or b.empty:
            verdict["checkpoints"][f"ckpt-{st}"] = {
                "status": "NOT EVALUABLE",
                "lam0.1": None if a.empty else float(a.handoff_rate_pct.iloc[0]),
                "lam1.0": None if b.empty else float(b.handoff_rate_pct.iloc[0])}
            ok = False
            continue
        ra, rb = float(a.handoff_rate_pct.iloc[0]), float(b.handoff_rate_pct.iloc[0])
        gap = ra - rb
        passed = gap >= GAP_MIN
        ok = ok and passed
        verdict["checkpoints"][f"ckpt-{st}"] = {
            "lam0.1_handoff_pct": ra, "lam1.0_handoff_pct": rb,
            "gap_points": round(gap, 2), "passes": bool(passed)}
    verdict["result"] = "PASS" if ok else "FAIL"
    verdict["notes"].append(
        "lambda=1.0 was killed at step 29/50 (WRAPPER_EXIT=137, SIGKILL after repeated "
        "KL-diagnostic OOM backoffs), so ckpt-50 was never written. The verdict does not "
        "depend on it: the direction is already wrong at ckpt-25, and the criterion "
        "requires both checkpoints.")
    json.dump(verdict, open(RUNS / "final5_verdict.json", "w"), indent=2)
    print("=== PRE-REGISTERED VERDICT ===")
    print(json.dumps(verdict, indent=2))
    print(f"\nwrote {TABLES/'final5_dev.csv'}")


if __name__ == "__main__":
    main()
