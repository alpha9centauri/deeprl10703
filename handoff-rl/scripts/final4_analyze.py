"""final4 TEST analysis: three primary comparisons, Holm-corrected across three.

Primary (PREREG_final4.md): each selected checkpoint vs same-rate random on
MATH TEST accuracy, paired bootstrap B = 10,000, two-sided p from the bootstrap,
Holm at family-wise alpha = 0.05.

Secondary: excess-over-random difference-in-differences against R-immediate,
the direct comparison against final3 runA ckpt-100, and cost-matched Router 2.
All shared resample indices so the systems are compared on identical draws.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, ROOT, RUNS, TABLES, load_split, read_jsonl

B_BOOT, N_DRAWS, SEED, ALPHA = 10_000, 1_000, 20261125, 0.05
SCORED = ROOT / "results" / "scored"
FEATS = ROOT / "results" / "features"
FEATCOLS = ["mean_logprob", "min_logprob", "boxed_mean_logprob", "gen_tokens",
            "has_boxed", "hit_cap", "question_tokens"]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, prev = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        a = min(1.0, (len(ps) - rank) * ps[i])
        prev = max(prev, a)
        adj[i] = prev
    return adj


def boot(idx, a, b):
    d = (a[idx].mean(1) - b[idx].mean(1)) * 100.0
    p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    return (float(d.mean()), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)), float(min(1.0, max(p, 1.0 / B_BOOT))))


def bootk(idx, a, b):
    d = a[idx].mean(1) - b[idx].mean(1)
    return (float(d.mean()), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)))


def main():
    sel = json.load(open(RUNS / "final4_selected.json"))
    systems = [(f"lam {s['lambda']} {s['run']}-ckpt{s['step']}",
                f"{s['run']}-ckpt{s['step']}", s["lambda"]) for s in sel]
    extra = [("R-immediate", "rimmediate", None),
             ("final3 runA ckpt100", "runA-ckpt100", None)]
    rng = np.random.default_rng(SEED)
    rows, prim_rows, sec_rows, lvl_rows = [], [], [], []

    for ds in ("gsm8k", "math"):
        sm = {r["id"]: r for r in read_jsonl(SCORED / f"sr-refsmall-{ds}.jsonl")}
        bg = {r["id"]: r for r in read_jsonl(SCORED / f"sr-refbig-{ds}.jsonl")}
        base = load_split(ds, "test")
        ids = [r["id"] for r in base if r["id"] in sm and r["id"] in bg]
        lvl = {r["id"]: r.get("level") for r in base}
        sc = np.array([bool(sm[i]["correct"]) for i in ids], float)
        st = np.array([sm[i]["gen_tokens"] for i in ids], float)
        bc = np.array([bool(bg[i]["correct"]) for i in ids], float)
        bt = np.array([bg[i]["gen_tokens"] for i in ids], float)
        rescuable = (sc == 0) & (bc == 1)
        idx = rng.integers(0, len(ids), size=(B_BOOT, len(ids)))

        def add(name, hr, c, k, res=np.nan):
            rows.append({"dataset": ds, "system": name,
                         "handoff_rate_pct": round(hr, 2),
                         "accuracy": round(100 * c.mean(), 2),
                         "mean_cost": round(float(k.mean()), 1),
                         "pct_of_7B_alone": round(100 * k.mean() / (bt * C_BIG_BIG).mean(), 1),
                         "rescue_share_of_handoffs_pct": res, "n": len(c)})

        add("1.5B alone", 0.0, sc, st)
        add("7B alone", 100.0, bc, bt * C_BIG_BIG)
        S = {}
        for label, run, lam in systems + extra:
            f = RUNS / f"test_{run}_{ds}.jsonl"
            if not f.exists():
                print(f"[skip] {f.name}"); continue
            m = {r["id"]: r for r in read_jsonl(f)}
            h = np.array([m[i]["handoff"] for i in ids], bool)
            corr = np.array([m[i]["correct"] for i in ids], float)
            cost = np.array([m[i]["cost"] for i in ids], float)
            r = float(h.mean())
            add(label, 100 * r, corr, cost,
                round(100 * rescuable[h].mean(), 2) if h.any() else np.nan)
            S[label] = dict(h=h, corr=corr, cost=cost, rate=r,
                            rnd_c=(1 - r) * sc + r * bc,
                            rnd_k=st + r * bt * C_BIG_BIG)

        if ds != "math":
            continue

        # ---- primary ----
        for label, run, lam in systems:
            if label not in S:
                continue
            A = S[label]
            m_, lo, hi, p = boot(idx, A["corr"], A["rnd_c"])
            mk, lk, hk = bootk(idx, A["cost"], A["rnd_k"])
            prim_rows.append({"lambda": lam, "system": label,
                              "handoff_rate_pct": round(100 * A["rate"], 2),
                              "d_accuracy": round(m_, 3),
                              "ci95": f"[{lo:.3f}, {hi:.3f}]", "p_raw": round(p, 5),
                              "d_cost": round(mk, 1),
                              "cost_ci95": f"[{lk:.1f}, {hk:.1f}]"})
        for r_, a in zip(prim_rows, holm([r["p_raw"] for r in prim_rows])):
            r_["p_holm"] = round(a, 5)
            r_["significant_holm_0.05"] = bool(a < ALPHA)

        # ---- secondary ----
        R = S.get("R-immediate")
        exR = ((R["corr"][idx].mean(1) - R["rnd_c"][idx].mean(1)) * 100
               if R is not None else None)
        A100 = S.get("final3 runA ckpt100")
        for label, run, lam in systems:
            if label not in S:
                continue
            A = S[label]
            if exR is not None:
                exA = (A["corr"][idx].mean(1) - A["rnd_c"][idx].mean(1)) * 100
                d = exA - exR
                sec_rows.append({"system": label, "vs":
                                 "R-immediate (excess-over-random diff-in-diff)",
                                 "d_accuracy": round(float(d.mean()), 3),
                                 "ci95": f"[{np.percentile(d,2.5):.3f}, {np.percentile(d,97.5):.3f}]",
                                 "p": round(float(min(1, max(2*min((d<=0).mean(),(d>=0).mean()), 1/B_BOOT))), 5)})
            if A100 is not None:
                m_, lo, hi, p = boot(idx, A["corr"], A100["corr"])
                mk, lk, hk = bootk(idx, A["cost"], A100["cost"])
                sec_rows.append({"system": label, "vs": "final3 runA ckpt100",
                                 "d_accuracy": round(m_, 3),
                                 "ci95": f"[{lo:.3f}, {hi:.3f}]", "p": round(p, 5),
                                 "d_cost": round(mk, 1)})

        # ---- cost-matched Router 2 ----
        fd, ft = FEATS / "w5_dev_math.csv", FEATS / "w5_test_math.csv"
        if fd.exists() and ft.exists():
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            dev = pd.read_csv(fd)
            dtar = {r["id"]: r for r in read_jsonl(FEATS / "w5_dev_math_target.jsonl")}
            dev["y"] = dev["id"].map(lambda i: 0 if dtar[i]["small_correct"] else 1)
            scal = StandardScaler().fit(dev[FEATCOLS].to_numpy(float))
            clf = LogisticRegression(max_iter=2000).fit(
                scal.transform(dev[FEATCOLS].to_numpy(float)), dev["y"].to_numpy())
            te = pd.read_csv(ft)
            sco = dict(zip(te["id"], clf.predict_proba(
                scal.transform(te[FEATCOLS].to_numpy(float)))[:, 1]))
            s_ = np.array([sco[i] for i in ids]); order = np.argsort(-s_)
            for label, run, lam in systems:
                if label not in S:
                    continue
                A = S[label]; target = float(A["cost"].mean()); best = None
                for k in range(0, len(s_) + 1, max(1, len(s_) // 300)):
                    mk_ = np.zeros(len(s_), bool); mk_[order[:k]] = True
                    c = float((st + np.where(mk_, bt * C_BIG_BIG, 0.0)).mean())
                    if best is None or abs(c - target) < abs(best[1] - target):
                        best = (k, c, mk_.copy())
                k, c, mk_ = best
                corr = np.where(mk_, bc, sc).astype(float)
                m_, lo, hi, p = boot(idx, A["corr"], corr)
                sec_rows.append({"system": label,
                                 "vs": f"Router 2 COST-matched ({100*mk_.mean():.1f}%)",
                                 "d_accuracy": round(m_, 3),
                                 "ci95": f"[{lo:.3f}, {hi:.3f}]", "p": round(p, 5),
                                 "d_cost": round(c - target, 1)})

        levels = np.array([lvl.get(i) for i in ids])
        lvk = lambda x: int(re.search(r"\d+", str(x)).group()) if re.search(r"\d+", str(x)) else 99
        for L in sorted({x for x in levels if x}, key=lvk):
            msk = levels == L
            row = {"level": lvk(L), "n": int(msk.sum()),
                   "acc_1.5B": round(100 * sc[msk].mean(), 2),
                   "acc_7B": round(100 * bc[msk].mean(), 2),
                   "rescuable_pct": round(100 * rescuable[msk].mean(), 2)}
            for label, _, _ in systems:
                if label in S:
                    row[f"{label}_handoff_pct"] = round(100 * S[label]["h"][msk].mean(), 2)
            lvl_rows.append(row)

    TABLES.mkdir(parents=True, exist_ok=True)
    m = pd.DataFrame(rows); pd.set_option("display.width", 250)
    m.to_csv(TABLES / "final4_test_main.csv", index=False)
    P = pd.DataFrame(prim_rows); P.to_csv(TABLES / "final4_test_primary.csv", index=False)
    pd.DataFrame(sec_rows).to_csv(TABLES / "final4_test_secondary.csv", index=False)
    pd.DataFrame(lvl_rows).to_csv(TABLES / "final4_test_by_level.csv", index=False)
    print(m[m.dataset == "math"].to_string(index=False)); print()
    print("=== PRIMARY, Holm across three ==="); print(P.to_string(index=False)); print()
    print("=== SECONDARY ==="); print(pd.DataFrame(sec_rows).to_string(index=False))


if __name__ == "__main__":
    main()
