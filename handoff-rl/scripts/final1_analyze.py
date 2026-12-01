"""Final-phase analysis: restart-mode comparison, rescue targeting, difficulty.

Everything is on the same 1,000 DEV questions per dataset. The same-rate random
comparator appears twice on purpose: an empirical 1,000-draw distribution for the
headline range, and a per-question expectation for the paired bootstrap, because
resampling the questions and the routing coin together would mix two variances.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, RUNS, TABLES, load_split, read_jsonl

B_BOOT, N_DRAWS, SEED = 10_000, 1_000, 20261124
SYSTEMS = ["e2-restart", "r-immediate", "r-early"]
EVALNAME = {"e2-restart": None, "r-immediate": "final1-rimmediate",
            "r-early": "final1-rearly"}


def base_arrays(ds, n=1000):
    base = {r["id"]: r for r in read_jsonl(RUNS / f"eval_base_{ds}.jsonl")}
    big = {r["id"]: r for r in read_jsonl(RUNS / f"devref_big_{ds}_{n}.jsonl")}
    ids = sorted(set(base) & set(big))
    return ids, base, big


def e2_restart(ds, ids, big):
    """E2 evaluated in restart mode, rebuilt from saved outputs."""
    m = {r["id"]: r for r in read_jsonl(RUNS / f"eval_e2_{ds}.jsonl")}
    h = np.array([m[i]["handoff"] for i in ids], bool)
    corr = np.array([big[i]["correct"] if m[i]["handoff"] else m[i]["correct"]
                     for i in ids], float)
    cost = np.array([m[i]["small_tokens"] + big[i]["big_tokens"] * C_BIG_BIG
                     if m[i]["handoff"] else m[i]["cost"] for i in ids], float)
    return h, corr, cost


def paired(a_c, b_c, a_k, b_k, rng):
    n = len(a_c)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    da = (a_c[idx].mean(1) - b_c[idx].mean(1)) * 100.0
    dk = a_k[idx].mean(1) - b_k[idx].mean(1)
    q = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return (float(da.mean()), *q(da)), (float(dk.mean()), *q(dk))


def main():
    rng = np.random.default_rng(SEED)
    TABLES.mkdir(parents=True, exist_ok=True)
    main_rows, rand_rows, resc_rows, paired_rows = [], [], [], []
    store = {}

    for ds in ("gsm8k", "math"):
        ids, base, big = base_arrays(ds)
        sc = np.array([base[i]["correct"] for i in ids], float)
        st = np.array([base[i]["small_tokens"] for i in ids], float)
        bc = np.array([big[i]["correct"] for i in ids], float)
        bt = np.array([big[i]["big_tokens"] for i in ids], float)
        big_cost = bt * C_BIG_BIG
        rescuable = (sc == 0) & (bc == 1)
        add = lambda name, hr, c, k: main_rows.append(
            {"dataset": ds, "system": name, "handoff_rate_pct": hr,
             "accuracy": round(100 * c.mean(), 2),
             "mean_cost": round(float(k.mean()), 1),
             "pct_of_7B_alone": round(100 * k.mean() / big_cost.mean(), 1),
             "n": len(ids)})
        add("1.5B alone", 0.0, sc, st)
        add("7B alone", 100.0, bc, big_cost)
        store[ds] = dict(ids=ids, sc=sc, st=st, bc=bc, bt=bt, big_cost=big_cost,
                         rescuable=rescuable, systems={})

        for sysname in SYSTEMS:
            run = EVALNAME[sysname]
            if run is None:
                h, corr, cost = e2_restart(ds, ids, big)
                ok = ids
            else:
                f = RUNS / f"eval_{run}_{ds}.jsonl"
                if not f.exists():
                    print(f"[skip] {f} missing")
                    continue
                m = {r["id"]: r for r in read_jsonl(f)}
                ok = [i for i in ids if i in m]
                h = np.array([m[i]["handoff"] for i in ok], bool)
                corr = np.array([m[i]["correct"] for i in ok], float)
                cost = np.array([m[i]["cost"] for i in ok], float)
            sel = np.array([ids.index(i) for i in ok])
            r = float(h.mean())
            add(sysname, round(100 * r, 2), corr, cost)
            store[ds]["systems"][sysname] = dict(ids=ok, h=h, corr=corr, cost=cost,
                                                 sel=sel, rate=r)

            res = rescuable[sel]
            resc_rows.append({
                "dataset": ds, "system": sysname, "n_handoffs": int(h.sum()),
                "share_of_handoffs_rescuable":
                    round(100 * res[h].mean(), 2) if h.any() else float("nan"),
                "p_handoff_given_rescuable":
                    round(100 * h[res].mean(), 2) if res.any() else float("nan"),
                "p_handoff_given_not_rescuable":
                    round(100 * h[~res].mean(), 2) if (~res).any() else float("nan"),
                "n_rescuable": int(res.sum()), "n_not_rescuable": int((~res).sum())})

            # same-rate random, empirical
            n2, k = len(ok), int(round(r * len(ok)))
            sc2, bc2, st2, bt2 = sc[sel], bc[sel], st[sel], bt[sel]
            accs, costs = np.empty(N_DRAWS), np.empty(N_DRAWS)
            for j in range(N_DRAWS):
                mk = np.zeros(n2, bool)
                if k:
                    mk[rng.choice(n2, size=k, replace=False)] = True
                accs[j] = 100 * np.where(mk, bc2, sc2).mean()
                costs[j] = (st2 + np.where(mk, bt2 * C_BIG_BIG, 0.0)).mean()
            rand_rows.append({
                "dataset": ds, "for_system": sysname,
                "handoff_rate_pct": round(100 * r, 2), "n_routed": k,
                "random_acc_mean": round(float(accs.mean()), 2),
                "random_acc_lo95": round(float(np.percentile(accs, 2.5)), 2),
                "random_acc_hi95": round(float(np.percentile(accs, 97.5)), 2),
                "random_cost_mean": round(float(costs.mean()), 1),
                "random_cost_lo95": round(float(np.percentile(costs, 2.5)), 1),
                "random_cost_hi95": round(float(np.percentile(costs, 97.5)), 1)})

        # paired bootstrap for the two new warm-ups
        for sysname in ("r-immediate", "r-early"):
            if sysname not in store[ds]["systems"]:
                continue
            S = store[ds]["systems"][sysname]
            sel, r = S["sel"], S["rate"]
            sc2, bc2, st2, bt2 = sc[sel], bc[sel], st[sel], bt[sel]
            comparators = [
                (f"same-rate random (r={100*r:.1f}%)",
                 (1 - r) * sc2 + r * bc2, st2 + r * bt2 * C_BIG_BIG),
                ("1.5B alone", sc2, st2)]
            if "e2-restart" in store[ds]["systems"]:
                E = store[ds]["systems"]["e2-restart"]
                comparators.insert(1, ("E2-restart", E["corr"][sel], E["cost"][sel]))
            for cname, cc, ck in comparators:
                (ma, la, ha), (mk_, lk, hk) = paired(S["corr"], cc, S["cost"], ck, rng)
                paired_rows.append({
                    "dataset": ds, "system": sysname, "vs": cname,
                    "d_accuracy": round(ma, 3), "d_acc_lo95": round(la, 3),
                    "d_acc_hi95": round(ha, 3),
                    "acc_ci_excludes_zero": bool(la > 0 or ha < 0),
                    "d_cost": round(mk_, 1), "d_cost_lo95": round(lk, 1),
                    "d_cost_hi95": round(hk, 1),
                    "cost_ci_excludes_zero": bool(lk > 0 or hk < 0),
                    "B": B_BOOT, "seed": SEED})

    m = pd.DataFrame(main_rows); pd.set_option("display.width", 210)
    m.to_csv(TABLES / "final1_main.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(TABLES / "final1_random.csv", index=False)
    pd.DataFrame(resc_rows).to_csv(TABLES / "final1_rescue.csv", index=False)
    p = pd.DataFrame(paired_rows); p.to_csv(TABLES / "final1_paired.csv", index=False)

    # success test
    succ = []
    for sysname in ("r-immediate", "r-early"):
        q = p[(p.dataset == "math") & (p.system == sysname)
              & p["vs"].str.startswith("same-rate")]
        if q.empty:
            continue
        q = q.iloc[0]
        acc_ok = q.d_accuracy > 0 and q.acc_ci_excludes_zero
        cost_ok = (q.d_cost <= 0) or (not q.cost_ci_excludes_zero)
        succ.append({"dataset": "math", "system": sysname, "vs": q["vs"],
                     "d_accuracy": q.d_accuracy,
                     "acc_ci": f"[{q.d_acc_lo95}, {q.d_acc_hi95}]",
                     "acc_ci_excludes_zero": q.acc_ci_excludes_zero,
                     "d_cost": q.d_cost, "cost_ci": f"[{q.d_cost_lo95}, {q.d_cost_hi95}]",
                     "cost_equal_or_lower": cost_ok,
                     "result": "PASS" if (acc_ok and cost_ok) else "FAIL"})
    s = pd.DataFrame(succ); s.to_csv(TABLES / "final1_success.csv", index=False)

    # MATH difficulty breakdown
    lv = {r["id"]: r.get("level") for r in load_split("math", "dev")}
    ids = store["math"]["ids"]
    levels = np.array([lv.get(i) for i in ids])
    best = max((k for k in ("r-immediate", "r-early")
                if k in store["math"]["systems"]),
               key=lambda k: store["math"]["systems"][k]["corr"].mean(), default=None)
    drows = []
    def lv_key(x):
        import re
        m = re.search(r"\d+", str(x))
        return int(m.group()) if m else 99

    for L in sorted({x for x in levels if x is not None}, key=lv_key):
        msk = levels == L
        row = {"level": lv_key(L), "level_raw": str(L), "n": int(msk.sum()),
               "acc_1.5B": round(100 * store["math"]["sc"][msk].mean(), 2),
               "acc_7B": round(100 * store["math"]["bc"][msk].mean(), 2),
               "rescuable_pct": round(100 * store["math"]["rescuable"][msk].mean(), 2)}
        for sysname in ("e2-restart", best):
            if sysname is None or sysname not in store["math"]["systems"]:
                continue
            S = store["math"]["systems"][sysname]
            sub = msk[S["sel"]]
            tag = "e2" if sysname == "e2-restart" else "best"
            row[f"{tag}_handoff_pct"] = round(100 * S["h"][sub].mean(), 2)
            row[f"{tag}_accuracy"] = round(100 * S["corr"][sub].mean(), 2)
            row[f"{tag}_mean_cost"] = round(float(S["cost"][sub].mean()), 1)
        drows.append(row)
    d = pd.DataFrame(drows)
    d.to_csv(TABLES / "final1_math_by_level.csv", index=False)
    json.dump({"best_new_warmup": best}, open(RUNS / "final1_best.json", "w"), indent=2)

    print(m.to_string(index=False)); print()
    print(pd.DataFrame(resc_rows).to_string(index=False)); print()
    print(p[p.dataset == "math"].to_string(index=False)); print()
    print(s.to_string(index=False)); print()
    print(d.to_string(index=False))
    print(f"\nbest new warm-up: {best}")
    for f in ("final1_main", "final1_random", "final1_rescue", "final1_paired",
              "final1_success", "final1_math_by_level"):
        print(f"wrote {TABLES/f}.csv")


if __name__ == "__main__":
    main()
