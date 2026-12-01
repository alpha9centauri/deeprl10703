"""final6: across-seed test of the headline result. CPU only.

Primary: mean MATH TEST excess over same-rate random across the three new seeds
plus the original final4 lambda=0.1 run, against zero, with a 95% t-interval
ACROSS RUNS (the unit of analysis is a training run, not a question).

The per-seed within-run paired bootstrap (B=10,000) is also reported, but it
answers a different question and cannot speak to seed variation.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, ROOT, RUNS, TABLES, load_split, read_jsonl

B_BOOT, SEED = 10_000, 20261130
SCORED = ROOT / "results" / "scored"
SEEDS = [("50205", "final6-seed50205-ckpt25"), ("50206", "final6-seed50206-ckpt25"),
         ("50207", "final6-seed50207-ckpt25")]
ORIG = ("50204 (final4, original)", "final4-lam0.1-ckpt25")


def load(ds):
    sm = {r["id"]: r for r in read_jsonl(SCORED / f"sr-refsmall-{ds}.jsonl")}
    bg = {r["id"]: r for r in read_jsonl(SCORED / f"sr-refbig-{ds}.jsonl")}
    ids = [r["id"] for r in load_split(ds, "test") if r["id"] in sm and r["id"] in bg]
    return (ids,
            np.array([bool(sm[i]["correct"]) for i in ids], float),
            np.array([sm[i]["gen_tokens"] for i in ids], float),
            np.array([bool(bg[i]["correct"]) for i in ids], float),
            np.array([bg[i]["gen_tokens"] for i in ids], float))


def main():
    rng = np.random.default_rng(SEED)
    rows, did_rows = [], []
    for ds in ("math", "gsm8k"):
        ids, sc, st, bc, bt = load(ds)
        idx = rng.integers(0, len(ids), size=(B_BOOT, len(ids)))
        R = None
        f = RUNS / f"test_rimmediate_{ds}.jsonl"
        if f.exists():
            m = {r["id"]: r for r in read_jsonl(f)}
            hr = np.array([m[i]["handoff"] for i in ids], bool)
            rr = float(hr.mean())
            R = dict(corr=np.array([m[i]["correct"] for i in ids], float),
                     rnd=(1 - rr) * sc + rr * bc)
        for tag, run in SEEDS + [ORIG]:
            p = RUNS / f"test_{run}_{ds}.jsonl"
            if not p.exists():
                print(f"[skip] {p.name}"); continue
            m = {r["id"]: r for r in read_jsonl(p)}
            h = np.array([m[i]["handoff"] for i in ids], bool)
            c = np.array([m[i]["correct"] for i in ids], float)
            k = np.array([m[i]["cost"] for i in ids], float)
            r = float(h.mean())
            rnd_c = (1 - r) * sc + r * bc
            rnd_k = st + r * bt * C_BIG_BIG
            d = (c[idx].mean(1) - rnd_c[idx].mean(1)) * 100
            p2 = 2 * min((d <= 0).mean(), (d >= 0).mean())
            rows.append({"dataset": ds, "seed": tag,
                         "handoff_rate_pct": round(100 * r, 2),
                         "accuracy": round(100 * float(c.mean()), 2),
                         "mean_cost": round(float(k.mean()), 1),
                         "same_rate_random": round(100 * float(rnd_c.mean()), 2),
                         "excess": round(100 * float(c.mean() - rnd_c.mean()), 3),
                         "excess_ci95": f"[{np.percentile(d,2.5):.2f}, {np.percentile(d,97.5):.2f}]",
                         "p_within_run": round(float(min(1, max(p2, 1/B_BOOT))), 5),
                         "d_cost_vs_random": round(float((k - rnd_k).mean()), 1)})
            if ds == "math" and R is not None:
                exA = (c[idx].mean(1) - rnd_c[idx].mean(1)) * 100
                exR = (R["corr"][idx].mean(1) - R["rnd"][idx].mean(1)) * 100
                dd = exA - exR
                did_rows.append({"seed": tag, "did_vs_rimmediate": round(float(dd.mean()), 3),
                                 "ci95": f"[{np.percentile(dd,2.5):.2f}, {np.percentile(dd,97.5):.2f}]",
                                 "p": round(float(min(1, max(2*min((dd<=0).mean(),(dd>=0).mean()), 1/B_BOOT))), 5)})

    df = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "final6_seeds.csv", index=False)
    pd.DataFrame(did_rows).to_csv(TABLES / "final6_did.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[df.dataset == "math"].to_string(index=False)); print()
    print(df[df.dataset == "gsm8k"].to_string(index=False)); print()

    # ---- primary: across-run t-interval ----
    def across(vals, label):
        v = np.array(vals, float); n = len(v)
        mean = v.mean(); sd = v.std(ddof=1); se = sd / np.sqrt(n)
        from scipy import stats
        t = stats.t.ppf(0.975, n - 1)
        lo, hi = mean - t * se, mean + t * se
        pv = float(2 * (1 - stats.t.cdf(abs(mean / se), n - 1))) if se > 0 else float("nan")
        return {"set": label, "n_runs": n, "mean_excess": round(float(mean), 3),
                "sd": round(float(sd), 3), "se": round(float(se), 3),
                "ci95_lo": round(float(lo), 3), "ci95_hi": round(float(hi), 3),
                "excludes_zero": bool(lo > 0 or hi < 0), "p": round(pv, 5),
                "values": [round(x, 3) for x in v]}

    M = df[df.dataset == "math"].set_index("seed")
    new = [M.loc[t, "excess"] for t, _ in SEEDS if t in M.index]
    allr = new + ([M.loc[ORIG[0], "excess"]] if ORIG[0] in M.index else [])
    out = [across(allr, "PRIMARY: 3 new seeds + original final4 run"),
           across(new, "3 new seeds only (free of the prompt-draw caveat)")]
    json.dump(out, open(RUNS / "final6_primary.json", "w"), indent=2)
    print("=== PRIMARY TEST (across runs) ===")
    for o in out:
        print(f"  {o['set']}")
        print(f"    values {o['values']}  mean {o['mean_excess']:+.3f}  sd {o['sd']:.3f}")
        print(f"    95% CI [{o['ci95_lo']:+.3f}, {o['ci95_hi']:+.3f}]  "
              f"excludes zero: {o['excludes_zero']}  p={o['p']}")
    print("\n=== GRPO-over-warm-up diff-in-diff vs R-immediate (MATH TEST) ===")
    print(pd.DataFrame(did_rows).to_string(index=False))


if __name__ == "__main__":
    main()
