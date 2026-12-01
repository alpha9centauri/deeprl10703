"""final2 analysis: lambda sweep checkpoints in restart mode.

Every number is on the same 1,000 DEV questions per dataset that final1 used, so
the checkpoints, R-immediate and the baselines are directly comparable.

The same-rate random comparator appears twice on purpose, as in final1: an
empirical 1,000-draw distribution for the headline range, and a per-question
expectation for the paired bootstrap, because resampling the questions and the
routing coin together would mix two variances. Bootstrap resample indices are
drawn once per dataset and shared by every comparison, so differences between
checkpoints are not an artefact of different resamples.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, RUNS, TABLES, load_split, read_jsonl

B_BOOT, N_DRAWS, SEED = 10_000, 1_000, 20261125
LAMBDAS = [0.1, 0.3, 1.0]
STEPS = [100, 200, 300, 400]
RIMM = "final1-rimmediate"


def ckpt_runs():
    """(label, lambda, step, eval run-name) for every checkpoint that exists."""
    out = []
    for lam in LAMBDAS:
        for st in STEPS:
            run = f"final2-lam{lam}-ckpt{st}"
            if (RUNS / f"eval_{run}_math.jsonl").exists():
                out.append((f"lam{lam} step{st}", lam, st, run))
    return out


def load_eval(run, ds, ids):
    f = RUNS / f"eval_{run}_{ds}.jsonl"
    if not f.exists():
        return None
    m = {r["id"]: r for r in read_jsonl(f)}
    ok = [i for i in ids if i in m]
    return dict(ids=ok,
                sel=np.array([ids.index(i) for i in ok]),
                h=np.array([m[i]["handoff"] for i in ok], bool),
                corr=np.array([m[i]["correct"] for i in ok], float),
                cost=np.array([m[i]["cost"] for i in ok], float),
                at_start=np.array([m[i]["handoff_at_start"] for i in ok], bool))


def paired(idx, a_c, b_c, a_k, b_k):
    da = (a_c[idx].mean(1) - b_c[idx].mean(1)) * 100.0
    dk = a_k[idx].mean(1) - b_k[idx].mean(1)
    q = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return (float(da.mean()), *q(da)), (float(dk.mean()), *q(dk))


def lv_key(x):
    m = re.search(r"\d+", str(x))
    return int(m.group()) if m else 99


def main():
    rng = np.random.default_rng(SEED)
    TABLES.mkdir(parents=True, exist_ok=True)
    runs = ckpt_runs()
    if not runs:
        print("no checkpoint evaluations found yet"); return
    print("checkpoints found: " + ", ".join(r[0] for r in runs))

    main_rows, rand_rows, paired_rows, lvl_rows = [], [], [], []
    store = {}

    for ds in ("gsm8k", "math"):
        base = {r["id"]: r for r in read_jsonl(RUNS / f"eval_base_{ds}.jsonl")}
        big = {r["id"]: r for r in read_jsonl(RUNS / f"devref_big_{ds}_1000.jsonl")}
        ids = sorted(set(base) & set(big))
        sc = np.array([base[i]["correct"] for i in ids], float)
        st = np.array([base[i]["small_tokens"] for i in ids], float)
        bc = np.array([big[i]["correct"] for i in ids], float)
        bt = np.array([big[i]["big_tokens"] for i in ids], float)
        big_cost = bt * C_BIG_BIG
        rescuable = (sc == 0) & (bc == 1)
        idx = rng.integers(0, len(ids), size=(B_BOOT, len(ids)))
        store[ds] = dict(ids=ids, sc=sc, st=st, bc=bc, bt=bt, big_cost=big_cost,
                         rescuable=rescuable, idx=idx, sys={})

        def add(name, lam, step, hr, c, k, res_share=np.nan, at_start=np.nan):
            main_rows.append({
                "dataset": ds, "system": name, "lambda": lam, "step": step,
                "handoff_rate_pct": round(hr, 2),
                "accuracy": round(100 * c.mean(), 2),
                "mean_cost": round(float(k.mean()), 1),
                "pct_of_7B_alone": round(100 * k.mean() / big_cost.mean(), 1),
                "rescue_share_of_handoffs_pct": res_share,
                "handoff_at_start_pct": at_start, "n": len(c)})

        add("1.5B alone", None, None, 0.0, sc, st)
        add("7B alone", None, None, 100.0, bc, big_cost)

        for name, run in [("R-immediate", RIMM)] + [(l, r) for l, _, _, r in runs]:
            S = load_eval(run, ds, ids)
            if S is None:
                print(f"[skip] eval_{run}_{ds}.jsonl missing"); continue
            lam, step = (None, None)
            for lbl, la, sp, _ in runs:
                if lbl == name:
                    lam, step = la, sp
            r = float(S["h"].mean())
            res = rescuable[S["sel"]]
            add(name, lam, step, 100 * r, S["corr"], S["cost"],
                round(100 * res[S["h"]].mean(), 2) if S["h"].any() else np.nan,
                round(100 * S["at_start"].mean(), 2))
            store[ds]["sys"][name] = {**S, "rate": r}

            # same-rate random, empirical
            n2, k = len(S["ids"]), int(round(r * len(S["ids"])))
            sc2, bc2, st2, bt2 = (x[S["sel"]] for x in (sc, bc, st, bt))
            accs, costs = np.empty(N_DRAWS), np.empty(N_DRAWS)
            for j in range(N_DRAWS):
                mk = np.zeros(n2, bool)
                if k:
                    mk[rng.choice(n2, size=k, replace=False)] = True
                accs[j] = 100 * np.where(mk, bc2, sc2).mean()
                costs[j] = (st2 + np.where(mk, bt2 * C_BIG_BIG, 0.0)).mean()
            rand_rows.append({
                "dataset": ds, "for_system": name,
                "handoff_rate_pct": round(100 * r, 2), "n_routed": k,
                "random_acc_mean": round(float(accs.mean()), 2),
                "random_acc_lo95": round(float(np.percentile(accs, 2.5)), 2),
                "random_acc_hi95": round(float(np.percentile(accs, 97.5)), 2),
                "random_cost_mean": round(float(costs.mean()), 1),
                "random_cost_lo95": round(float(np.percentile(costs, 2.5)), 1),
                "random_cost_hi95": round(float(np.percentile(costs, 97.5)), 1)})

        # paired bootstrap: every checkpoint vs the three comparators
        R = store[ds]["sys"].get("R-immediate")
        for lbl, lam, step, _ in runs:
            if lbl not in store[ds]["sys"]:
                continue
            S = store[ds]["sys"][lbl]
            sel, r = S["sel"], S["rate"]
            sc2, bc2, st2, bt2 = (x[sel] for x in (sc, bc, st, bt))
            comps = [(f"same-rate random (r={100*r:.1f}%)",
                      (1 - r) * sc2 + r * bc2, st2 + r * bt2 * C_BIG_BIG),
                     ("1.5B alone", sc2, st2)]
            if R is not None and len(R["ids"]) == len(S["ids"]):
                comps.append(("R-immediate", R["corr"], R["cost"]))
            sub_idx = store[ds]["idx"] if len(sel) == len(ids) else \
                rng.integers(0, len(sel), size=(B_BOOT, len(sel)))
            for cname, cc, ck in comps:
                (ma, la, ha), (mk_, lk, hk) = paired(
                    sub_idx, S["corr"], cc, S["cost"], ck)
                paired_rows.append({
                    "dataset": ds, "system": lbl, "lambda": lam, "step": step,
                    "vs": cname,
                    "d_accuracy": round(ma, 3), "d_acc_lo95": round(la, 3),
                    "d_acc_hi95": round(ha, 3),
                    "acc_ci_excludes_zero": bool(la > 0 or ha < 0),
                    "d_cost": round(mk_, 1), "d_cost_lo95": round(lk, 1),
                    "d_cost_hi95": round(hk, 1),
                    "cost_ci_excludes_zero": bool(lk > 0 or hk < 0),
                    "B": B_BOOT, "seed": SEED})

    # MATH handoff rate by level, every checkpoint
    lv = {r["id"]: r.get("level") for r in load_split("math", "dev")}
    M = store["math"]
    levels = np.array([lv.get(i) for i in M["ids"]])
    for L in sorted({x for x in levels if x is not None}, key=lv_key):
        msk = levels == L
        row = {"level": lv_key(L), "level_raw": str(L), "n": int(msk.sum()),
               "acc_1.5B": round(100 * M["sc"][msk].mean(), 2),
               "acc_7B": round(100 * M["bc"][msk].mean(), 2),
               "rescuable_pct": round(100 * M["rescuable"][msk].mean(), 2)}
        for name, S in M["sys"].items():
            sub = msk[S["sel"]]
            key = name.replace(" ", "")
            row[f"{key}_handoff_pct"] = round(100 * S["h"][sub].mean(), 2)
            row[f"{key}_accuracy"] = round(100 * S["corr"][sub].mean(), 2)
            row[f"{key}_mean_cost"] = round(float(S["cost"][sub].mean()), 1)
        lvl_rows.append(row)

    p = pd.DataFrame(paired_rows)
    m = pd.DataFrame(main_rows)
    pd.set_option("display.width", 250)
    m.to_csv(TABLES / "final2_main.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(TABLES / "final2_random.csv", index=False)
    p.to_csv(TABLES / "final2_paired.csv", index=False)
    pd.DataFrame(lvl_rows).to_csv(TABLES / "final2_math_by_level.csv", index=False)

    # success test, MATH DEV, per checkpoint; a lambda passes if any of its
    # checkpoints does. Branch A: beat same-rate random on accuracy with the CI
    # excluding zero, at equal or lower cost. Branch B: match R-immediate's
    # accuracy at lower cost with the cost CI excluding zero.
    succ = []
    for lbl, lam, step, _ in runs:
        q = p[(p.dataset == "math") & (p.system == lbl)]
        if q.empty:
            continue
        rnd = q[q["vs"].str.startswith("same-rate")]
        rim = q[q["vs"] == "R-immediate"]
        A = B = False
        a_desc = b_desc = "n/a"
        if not rnd.empty:
            z = rnd.iloc[0]
            cost_ok = (z.d_cost <= 0) or (not z.cost_ci_excludes_zero)
            A = bool(z.d_accuracy > 0 and z.acc_ci_excludes_zero and cost_ok)
            a_desc = (f"dacc {z.d_accuracy:+.2f} [{z.d_acc_lo95}, {z.d_acc_hi95}]"
                      f" / dcost {z.d_cost:+.0f}")
        if not rim.empty:
            z = rim.iloc[0]
            match = (not z.acc_ci_excludes_zero) or z.d_accuracy > 0
            B = bool(match and z.d_cost < 0 and z.cost_ci_excludes_zero)
            b_desc = (f"dacc {z.d_accuracy:+.2f} [{z.d_acc_lo95}, {z.d_acc_hi95}]"
                      f" / dcost {z.d_cost:+.0f} "
                      f"[{z.d_cost_lo95}, {z.d_cost_hi95}]")
        succ.append({"dataset": "math", "system": lbl, "lambda": lam,
                     "step": step, "branchA_vs_random": A, "A_detail": a_desc,
                     "branchB_vs_rimmediate": B, "B_detail": b_desc,
                     "result": "PASS" if (A or B) else "FAIL"})
    s = pd.DataFrame(succ)
    s.to_csv(TABLES / "final2_success.csv", index=False)
    per_lam = (s.groupby("lambda")["result"]
               .apply(lambda c: "PASS" if (c == "PASS").any() else "FAIL")
               .reset_index().rename(columns={"result": "lambda_result"})
               if not s.empty else pd.DataFrame())
    if not per_lam.empty:
        per_lam.to_csv(TABLES / "final2_success_by_lambda.csv", index=False)

    best = None
    if not s.empty:
        mm = m[(m.dataset == "math") & m["step"].notna()]
        if not mm.empty:
            best = mm.loc[mm.accuracy.idxmax(), "system"]
    json.dump({"best_checkpoint_math_accuracy": best},
              open(RUNS / "final2_best.json", "w"), indent=2)

    print(m.to_string(index=False)); print()
    print(p[p.dataset == "math"].to_string(index=False)); print()
    print(s.to_string(index=False)); print()
    if not per_lam.empty:
        print(per_lam.to_string(index=False)); print()
    L = pd.DataFrame(lvl_rows)
    keep = ["level", "level_raw", "n", "acc_1.5B", "acc_7B", "rescuable_pct"]
    for nm in ("R-immediate", best):
        if nm:
            keep += [c for c in L.columns if c.startswith(nm.replace(" ", ""))]
    print(L[[c for c in dict.fromkeys(keep) if c in L.columns]].to_string(index=False))
    print(f"\nbest checkpoint by MATH DEV accuracy: {best}")
    for f in ("final2_main", "final2_random", "final2_paired",
              "final2_math_by_level", "final2_success",
              "final2_success_by_lambda"):
        print(f"wrote {TABLES/f}.csv")


if __name__ == "__main__":
    main()
