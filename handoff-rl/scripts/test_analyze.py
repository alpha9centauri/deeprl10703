"""Final TEST analysis: two primary comparisons, Holm-corrected; rest secondary.

Primary (pre-registered in PREREG_test.md): runA/ckpt-100 and runD/ckpt-25, each
against same-rate random routing on MATH TEST accuracy, paired bootstrap
B = 10,000, two-sided p from the bootstrap distribution, Holm-corrected across
the two at family-wise alpha = 0.05.

Same-rate random appears twice on purpose, as in every earlier phase: an
empirical 1,000-draw distribution for the headline range, and a per-question
expectation for the paired bootstrap, because resampling the questions and the
routing coin together would mix two variances.

Router 2 is fitted on DEV only and applied to TEST at each checkpoint's realised
TEST handoff rate.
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
PRIMARY = [("runA ckpt100", "runA-ckpt100"), ("runD ckpt25", "runD-ckpt25")]
LEARNED = [("R-immediate", "rimmediate")] + PRIMARY


def refs(ds):
    """1.5B and 7B alone on TEST, reused from the self-routing phase."""
    small = {r["id"]: r for r in read_jsonl(SCORED / f"sr-refsmall-{ds}.jsonl")}
    big = {r["id"]: r for r in read_jsonl(SCORED / f"sr-refbig-{ds}.jsonl")}
    return small, big


def paired_boot(idx, a_c, b_c, a_k, b_k):
    da = (a_c[idx].mean(1) - b_c[idx].mean(1)) * 100.0
    dk = a_k[idx].mean(1) - b_k[idx].mean(1)
    q = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    # two-sided bootstrap p: twice the smaller tail mass at zero
    p = 2.0 * min((da <= 0).mean(), (da >= 0).mean())
    p = float(min(1.0, max(p, 1.0 / B_BOOT)))
    return (float(da.mean()), *q(da), p), (float(dk.mean()), *q(dk))


def holm(pvals):
    """Holm-Bonferroni. Returns adjusted p in the original order."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, prev = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        a = min(1.0, (len(pvals) - rank) * pvals[i])
        prev = max(prev, a)          # enforce monotonicity
        adj[i] = prev
    return adj


def router2(ds, rates):
    """Fit on DEV only; apply to TEST at each given handoff rate."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fd, ft = FEATS / f"w5_dev_{ds}.csv", FEATS / f"w5_test_{ds}.csv"
    if not (fd.exists() and ft.exists()):
        return None
    dev = pd.read_csv(fd)
    dtar = {r["id"]: r for r in read_jsonl(FEATS / f"w5_dev_{ds}_target.jsonl")}
    dev["y"] = dev["id"].map(lambda i: 0 if dtar[i]["small_correct"] else 1)
    sc = StandardScaler().fit(dev[FEATCOLS].to_numpy(float))
    clf = LogisticRegression(max_iter=2000).fit(
        sc.transform(dev[FEATCOLS].to_numpy(float)), dev["y"].to_numpy())
    test = pd.read_csv(ft)
    score = clf.predict_proba(sc.transform(test[FEATCOLS].to_numpy(float)))[:, 1]
    out = {"ids": test["id"].tolist(), "score": score,
           "dev_auc": None}
    try:
        from sklearn.metrics import roc_auc_score
        out["dev_auc"] = float(roc_auc_score(
            dev["y"], clf.predict_proba(sc.transform(
                dev[FEATCOLS].to_numpy(float)))[:, 1]))
    except Exception:
        pass
    out["rates"] = rates
    return out


def main():
    rng = np.random.default_rng(SEED)
    TABLES.mkdir(parents=True, exist_ok=True)
    rows, rand_rows, paired_rows, lvl_rows, r2_rows = [], [], [], [], []
    primary = []

    for ds in ("gsm8k", "math"):
        small, big = refs(ds)
        base = load_split(ds, "test")
        ids = [r["id"] for r in base if r["id"] in small and r["id"] in big]
        lvl = {r["id"]: r.get("level") for r in base}
        sc = np.array([bool(small[i]["correct"]) for i in ids], float)
        st = np.array([small[i]["gen_tokens"] for i in ids], float)
        bc = np.array([bool(big[i]["correct"]) for i in ids], float)
        bt = np.array([big[i]["gen_tokens"] for i in ids], float)
        big_cost = bt * C_BIG_BIG
        rescuable = (sc == 0) & (bc == 1)
        idx = rng.integers(0, len(ids), size=(B_BOOT, len(ids)))
        pos = {i: k for k, i in enumerate(ids)}

        def add(name, hr, c, k, res=np.nan):
            rows.append({"dataset": ds, "system": name,
                         "handoff_rate_pct": round(hr, 2),
                         "accuracy": round(100 * c.mean(), 2),
                         "mean_cost": round(float(k.mean()), 1),
                         "pct_of_7B_alone": round(100 * k.mean() / big_cost.mean(), 1),
                         "rescue_share_of_handoffs_pct": res, "n": len(c)})

        add("1.5B alone", 0.0, sc, st)
        add("7B alone", 100.0, bc, big_cost)

        sysd = {}
        for label, run in LEARNED:
            f = RUNS / f"test_{run}_{ds}.jsonl"
            if not f.exists():
                print(f"[skip] {f} missing"); continue
            m = {r["id"]: r for r in read_jsonl(f)}
            ok = [i for i in ids if i in m]
            sel = np.array([pos[i] for i in ok])
            h = np.array([m[i]["handoff"] for i in ok], bool)
            corr = np.array([m[i]["correct"] for i in ok], float)
            cost = np.array([m[i]["cost"] for i in ok], float)
            r = float(h.mean())
            res = rescuable[sel]
            add(label, 100 * r, corr, cost,
                round(100 * res[h].mean(), 2) if h.any() else np.nan)
            sysd[label] = dict(ids=ok, sel=sel, h=h, corr=corr, cost=cost, rate=r)

            # empirical same-rate random
            n2, k = len(ok), int(round(r * len(ok)))
            sc2, bc2, st2, bt2 = (x[sel] for x in (sc, bc, st, bt))
            accs, costs = np.empty(N_DRAWS), np.empty(N_DRAWS)
            for j in range(N_DRAWS):
                mk = np.zeros(n2, bool)
                if k:
                    mk[rng.choice(n2, size=k, replace=False)] = True
                accs[j] = 100 * np.where(mk, bc2, sc2).mean()
                costs[j] = (st2 + np.where(mk, bt2 * C_BIG_BIG, 0.0)).mean()
            rand_rows.append({
                "dataset": ds, "for_system": label,
                "handoff_rate_pct": round(100 * r, 2), "n_routed": k,
                "random_acc_mean": round(float(accs.mean()), 2),
                "random_acc_lo95": round(float(np.percentile(accs, 2.5)), 2),
                "random_acc_hi95": round(float(np.percentile(accs, 97.5)), 2),
                "random_cost_mean": round(float(costs.mean()), 1)})

        # Router 2, matched to each learned system's realised TEST rate
        r2 = router2(ds, {k: v["rate"] for k, v in sysd.items()})
        r2sys = {}
        if r2 is not None:
            spos = {i: k for k, i in enumerate(r2["ids"])}
            for label, S in sysd.items():
                s = np.array([r2["score"][spos[i]] for i in S["ids"]])
                k = int(round(S["rate"] * len(s)))
                mk = np.zeros(len(s), bool)
                if k:
                    mk[np.argsort(-s)[:k]] = True
                sel = S["sel"]
                corr = np.where(mk, bc[sel], sc[sel]).astype(float)
                cost = st[sel] + np.where(mk, bt[sel] * C_BIG_BIG, 0.0)
                name = f"Router 2 @{100*S['rate']:.1f}%"
                add(name, 100 * mk.mean(), corr, cost,
                    round(100 * rescuable[sel][mk].mean(), 2) if mk.any() else np.nan)
                r2sys[label] = dict(corr=corr, cost=cost)
                rr = float(mk.mean())
                (ma, la, ha, pv), (mk2, lk, hk) = paired_boot(
                    idx if len(sel) == len(ids) else
                    rng.integers(0, len(sel), size=(B_BOOT, len(sel))),
                    corr, (1 - rr) * sc[sel] + rr * bc[sel],
                    cost, st[sel] + rr * bt[sel] * C_BIG_BIG)
                paired_rows.append({
                    "dataset": ds, "system": name,
                    "vs": f"same-rate random (r={100*rr:.1f}%)",
                    "d_accuracy": round(ma, 3), "d_acc_lo95": round(la, 3),
                    "d_acc_hi95": round(ha, 3), "p_two_sided": round(pv, 5),
                    "acc_ci_excludes_zero": bool(la > 0 or ha < 0),
                    "d_cost": round(mk2, 1), "d_cost_lo95": round(lk, 1),
                    "d_cost_hi95": round(hk, 1),
                    "cost_ci_excludes_zero": bool(lk > 0 or hk < 0),
                    "B": B_BOOT, "seed": SEED})
                r2_rows.append({"dataset": ds, "matched_to": label,
                                "handoff_rate_pct": round(100 * mk.mean(), 2),
                                "accuracy": round(100 * corr.mean(), 2),
                                "mean_cost": round(float(cost.mean()), 1),
                                "dev_auc": (round(r2["dev_auc"], 4)
                                            if r2["dev_auc"] else None)})

        # Extra, beyond the brief: Router 2 at the rate that matches each RL
        # checkpoint's COST rather than its handoff rate. Router 2 decides after
        # generating the small answer, so it always pays for it and its handoffs
        # land on harder (longer) questions; matching the rate therefore does not
        # match the spend, and the rate-matched comparison flatters it.
        if r2 is not None:
            spos2 = {i: k for k, i in enumerate(r2["ids"])}
            for label, S in sysd.items():
                s_ = np.array([r2["score"][spos2[i]] for i in S["ids"]])
                sel = S["sel"]
                target = float(S["cost"].mean())
                order = np.argsort(-s_)
                best = None
                for k in range(0, len(s_) + 1, max(1, len(s_) // 200)):
                    mk = np.zeros(len(s_), bool); mk[order[:k]] = True
                    c = float((st[sel] + np.where(mk, bt[sel] * C_BIG_BIG, 0.0)).mean())
                    if best is None or abs(c - target) < abs(best[1] - target):
                        best = (k, c, mk.copy())
                k, c, mk = best
                corr = np.where(mk, bc[sel], sc[sel]).astype(float)
                cost = st[sel] + np.where(mk, bt[sel] * C_BIG_BIG, 0.0)
                r2_rows.append({"dataset": ds, "matched_to": label + " (COST-matched)",
                                "handoff_rate_pct": round(100 * mk.mean(), 2),
                                "accuracy": round(100 * corr.mean(), 2),
                                "mean_cost": round(c, 1),
                                "dev_auc": (round(r2["dev_auc"], 4)
                                            if r2["dev_auc"] else None)})
                sub = idx if len(sel) == len(ids) else \
                    rng.integers(0, len(sel), size=(B_BOOT, len(sel)))
                (ma, la, ha, pv), (mk2, lk, hk) = paired_boot(
                    sub, S["corr"], corr, S["cost"], cost)
                paired_rows.append({
                    "dataset": ds, "system": label,
                    "vs": "Router 2 (COST-matched)",
                    "d_accuracy": round(ma, 3), "d_acc_lo95": round(la, 3),
                    "d_acc_hi95": round(ha, 3), "p_two_sided": round(pv, 5),
                    "acc_ci_excludes_zero": bool(la > 0 or ha < 0),
                    "d_cost": round(mk2, 1), "d_cost_lo95": round(lk, 1),
                    "d_cost_hi95": round(hk, 1),
                    "cost_ci_excludes_zero": bool(lk > 0 or hk < 0),
                    "B": B_BOOT, "seed": SEED})

        # paired bootstrap
        R = sysd.get("R-immediate")
        for label, S in sysd.items():
            sel, r = S["sel"], S["rate"]
            sc2, bc2, st2, bt2 = (x[sel] for x in (sc, bc, st, bt))
            comps = [(f"same-rate random (r={100*r:.1f}%)",
                      (1 - r) * sc2 + r * bc2, st2 + r * bt2 * C_BIG_BIG)]
            if R is not None and label != "R-immediate" and len(R["ids"]) == len(S["ids"]):
                comps.append(("R-immediate", R["corr"], R["cost"]))
            if label in r2sys:
                comps.append(("Router 2 (same rate)", r2sys[label]["corr"],
                              r2sys[label]["cost"]))
            comps.append(("1.5B alone", sc2, st2))
            sub = idx if len(sel) == len(ids) else \
                rng.integers(0, len(sel), size=(B_BOOT, len(sel)))
            for cname, cc, ck in comps:
                (ma, la, ha, pv), (mk_, lk, hk) = paired_boot(
                    sub, S["corr"], cc, S["cost"], ck)
                row = {"dataset": ds, "system": label, "vs": cname,
                       "d_accuracy": round(ma, 3), "d_acc_lo95": round(la, 3),
                       "d_acc_hi95": round(ha, 3), "p_two_sided": round(pv, 5),
                       "acc_ci_excludes_zero": bool(la > 0 or ha < 0),
                       "d_cost": round(mk_, 1), "d_cost_lo95": round(lk, 1),
                       "d_cost_hi95": round(hk, 1),
                       "cost_ci_excludes_zero": bool(lk > 0 or hk < 0),
                       "B": B_BOOT, "seed": SEED}
                paired_rows.append(row)
                if (ds == "math" and cname.startswith("same-rate")
                        and label in dict(PRIMARY)):
                    primary.append(row)

        if ds == "math":
            levels = np.array([lvl.get(i) for i in ids])
            lvk = lambda x: int(re.search(r"\d+", str(x)).group()) if re.search(r"\d+", str(x)) else 99
            for L in sorted({x for x in levels if x}, key=lvk):
                msk = levels == L
                row = {"level": lvk(L), "n": int(msk.sum()),
                       "acc_1.5B": round(100 * sc[msk].mean(), 2),
                       "acc_7B": round(100 * bc[msk].mean(), 2),
                       "rescuable_pct": round(100 * rescuable[msk].mean(), 2)}
                for label, S in sysd.items():
                    sub = msk[S["sel"]]
                    row[f"{label}_handoff_pct"] = round(100 * S["h"][sub].mean(), 2)
                    row[f"{label}_accuracy"] = round(100 * S["corr"][sub].mean(), 2)
                lvl_rows.append(row)

    # ---- Holm across the two primary comparisons ----
    ps = [r["p_two_sided"] for r in primary]
    adj = holm(ps) if ps else []
    prim = []
    for r, a in zip(primary, adj):
        prim.append({"comparison": f"{r['system']} vs {r['vs']} (MATH TEST)",
                     "d_accuracy": r["d_accuracy"],
                     "ci95": f"[{r['d_acc_lo95']}, {r['d_acc_hi95']}]",
                     "p_raw": r["p_two_sided"], "p_holm": round(a, 5),
                     "significant_holm_0.05": bool(a < ALPHA),
                     "d_cost": r["d_cost"],
                     "cost_ci95": f"[{r['d_cost_lo95']}, {r['d_cost_hi95']}]"})

    m = pd.DataFrame(rows); pd.set_option("display.width", 250)
    m.to_csv(TABLES / "test_main.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(TABLES / "test_random.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(TABLES / "test_paired.csv", index=False)
    pd.DataFrame(lvl_rows).to_csv(TABLES / "test_math_by_level.csv", index=False)
    pd.DataFrame(r2_rows).to_csv(TABLES / "test_router2.csv", index=False)
    P = pd.DataFrame(prim); P.to_csv(TABLES / "test_primary.csv", index=False)
    json.dump(prim, open(RUNS / "test_primary.json", "w"), indent=2)

    print(m[m.dataset == "math"].to_string(index=False)); print()
    print(m[m.dataset == "gsm8k"].to_string(index=False)); print()
    print("=== PRIMARY, Holm-corrected across two ===")
    print(P.to_string(index=False)); print()
    print(pd.DataFrame(lvl_rows).to_string(index=False))
    for f in ("test_main", "test_random", "test_paired", "test_math_by_level",
              "test_router2", "test_primary"):
        print(f"wrote {TABLES/f}.csv")


if __name__ == "__main__":
    main()
