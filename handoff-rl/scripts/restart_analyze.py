"""Restart-on-handoff: re-analysis of saved DEV outputs. CPU only, no generation.

restart(system) = that system's answer where it did not hand off, and the saved
big-alone answer where it did. Cost on a handed-off question is the small model's
tokens BEFORE the marker, plus big-alone's tokens x 5.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, C_BIG_SMALL, RUNS, TABLES, read_jsonl

B_BOOT, N_DRAWS, SEED = 10_000, 1_000, 20261118
SYSTEMS = ["e2", "e3-100", "e3-200"]


def load(ds):
    base = {r["id"]: r for r in read_jsonl(RUNS / f"eval_base_{ds}.jsonl")}
    big = {r["id"]: r for r in read_jsonl(RUNS / f"devref_big_{ds}_1000.jsonl")}
    ids = sorted(set(base) & set(big))
    out = {"ids": ids,
           "small_correct": np.array([base[i]["correct"] for i in ids], float),
           "small_tokens": np.array([base[i]["small_tokens"] for i in ids], float),
           "big_correct": np.array([big[i]["correct"] for i in ids], float),
           "big_tokens": np.array([big[i]["big_tokens"] for i in ids], float)}
    for s in SYSTEMS:
        f = RUNS / f"eval_{s}_{ds}.jsonl"
        if not f.exists():
            continue
        m = {r["id"]: r for r in read_jsonl(f)}
        h = np.array([m[i]["handoff"] for i in ids], bool)
        out[s] = {
            "handoff": h,
            "cont_correct": np.array([m[i]["correct"] for i in ids], float),
            "cont_cost": np.array([m[i]["cost"] for i in ids], float),
            "prefix_tokens": np.array([m[i]["small_tokens"] for i in ids], float),
        }
        # restart: substitute the saved big-alone answer wherever it handed off
        out[s]["rest_correct"] = np.where(h, out["big_correct"],
                                          out[s]["cont_correct"])
        out[s]["rest_cost"] = np.where(
            h, out[s]["prefix_tokens"] * C_BIG_SMALL + out["big_tokens"] * C_BIG_BIG,
            out[s]["cont_cost"])
    return out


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
    main_rows, paired_rows, rand_rows, ho_rows = [], [], [], []

    for ds in ("gsm8k", "math"):
        d = load(ds)
        n = len(d["ids"])
        sc, st = d["small_correct"], d["small_tokens"]
        bc, bt = d["big_correct"], d["big_tokens"]
        big_cost = bt * C_BIG_BIG
        add = lambda name, hr, c, k: main_rows.append(
            {"dataset": ds, "system": name, "handoff_rate_pct": hr,
             "accuracy": round(100 * c.mean(), 2), "mean_cost": round(float(k.mean()), 1),
             "pct_of_big_alone": round(100 * k.mean() / big_cost.mean(), 1), "n": n})
        add("small alone", 0.0, sc, st)
        add("big alone", 100.0, bc, big_cost)

        for s in SYSTEMS:
            if s not in d:
                continue
            h = d[s]["handoff"]
            r = float(h.mean())
            add(f"{s}-continue", round(100 * r, 2), d[s]["cont_correct"], d[s]["cont_cost"])
            add(f"{s}-restart", round(100 * r, 2), d[s]["rest_correct"], d[s]["rest_cost"])

            # same-rate random routing, 1,000 draws
            k = int(round(r * n))
            accs, costs = np.empty(N_DRAWS), np.empty(N_DRAWS)
            for j in range(N_DRAWS):
                mk = np.zeros(n, bool)
                if k:
                    mk[rng.choice(n, size=k, replace=False)] = True
                accs[j] = 100.0 * np.where(mk, bc, sc).mean()
                costs[j] = (st + np.where(mk, big_cost, 0.0)).mean()
            rand_rows.append({"dataset": ds, "for_system": s,
                              "handoff_rate_pct": round(100 * r, 2), "n_routed": k,
                              "random_acc_mean": round(float(accs.mean()), 2),
                              "random_acc_lo95": round(float(np.percentile(accs, 2.5)), 2),
                              "random_acc_hi95": round(float(np.percentile(accs, 97.5)), 2),
                              "random_cost_mean": round(float(costs.mean()), 1),
                              "random_cost_lo95": round(float(np.percentile(costs, 2.5)), 1),
                              "random_cost_hi95": round(float(np.percentile(costs, 97.5)), 1)})

            # accuracy on the handed-off questions only
            if h.any():
                ho_rows.append({
                    "dataset": ds, "system": s, "n_handed_off": int(h.sum()),
                    "restart_acc_on_handoffs": round(100 * d[s]["rest_correct"][h].mean(), 2),
                    "continue_acc_on_handoffs": round(100 * d[s]["cont_correct"][h].mean(), 2),
                    "small_alone_acc_on_handoffs": round(100 * sc[h].mean(), 2),
                    "restart_minus_continue": round(
                        100 * (d[s]["rest_correct"][h].mean() - d[s]["cont_correct"][h].mean()), 2),
                    "mean_cost_restart_on_handoffs": round(float(d[s]["rest_cost"][h].mean()), 1),
                    "mean_cost_continue_on_handoffs": round(float(d[s]["cont_cost"][h].mean()), 1)})

            # paired bootstrap: restart vs continue / same-rate random / small alone
            exp_c = (1 - r) * sc + r * bc          # per-question expectation of random
            exp_k = st + r * big_cost
            for cname, cc, ck in [
                    (f"{s}-continue", d[s]["cont_correct"], d[s]["cont_cost"]),
                    (f"same-rate random (r={100*r:.1f}%)", exp_c, exp_k),
                    ("small alone", sc, st)]:
                (ma, la, ha), (mk_, lk, hk) = paired(
                    d[s]["rest_correct"], cc, d[s]["rest_cost"], ck, rng)
                paired_rows.append({
                    "dataset": ds, "system": f"{s}-restart", "vs": cname,
                    "d_accuracy": round(ma, 3), "d_acc_lo95": round(la, 3),
                    "d_acc_hi95": round(ha, 3),
                    "acc_ci_excludes_zero": bool(la > 0 or ha < 0),
                    "d_cost": round(mk_, 1), "d_cost_lo95": round(lk, 1),
                    "d_cost_hi95": round(hk, 1),
                    "cost_ci_excludes_zero": bool(lk > 0 or hk < 0),
                    "B": B_BOOT, "seed": SEED})

    m = pd.DataFrame(main_rows); p = pd.DataFrame(paired_rows)
    r_ = pd.DataFrame(rand_rows); ho = pd.DataFrame(ho_rows)
    m.to_csv(TABLES / "restart_main.csv", index=False)
    p.to_csv(TABLES / "restart_paired.csv", index=False)
    r_.to_csv(TABLES / "restart_random.csv", index=False)
    ho.to_csv(TABLES / "restart_handoff_only.csv", index=False)

    # success test: MATH, E2-restart vs same-rate random
    q = p[(p.dataset == "math") & (p.system == "e2-restart")
          & p["vs"].str.startswith("same-rate")].iloc[0]
    acc_ok = q.d_accuracy > 0 and q.acc_ci_excludes_zero
    cost_ok = (q.d_cost <= 0) or (not q.cost_ci_excludes_zero)
    succ = pd.DataFrame([{
        "dataset": "math", "system": "e2-restart", "vs": q["vs"],
        "d_accuracy": q.d_accuracy, "acc_ci": f"[{q.d_acc_lo95}, {q.d_acc_hi95}]",
        "acc_ci_excludes_zero": q.acc_ci_excludes_zero,
        "d_cost": q.d_cost, "cost_ci": f"[{q.d_cost_lo95}, {q.d_cost_hi95}]",
        "cost_equal_or_lower": cost_ok,
        "result": "PASS" if (acc_ok and cost_ok) else "FAIL"}])
    succ.to_csv(TABLES / "restart_success.csv", index=False)

    pd.set_option("display.width", 210)
    print(m.to_string(index=False)); print()
    print(ho.to_string(index=False)); print()
    print(p[p.dataset == "math"].to_string(index=False)); print()
    print(succ.to_string(index=False))
    for f in ("restart_main", "restart_paired", "restart_random",
              "restart_handoff_only", "restart_success"):
        print(f"wrote {TABLES/f}.csv")


if __name__ == "__main__":
    main()
