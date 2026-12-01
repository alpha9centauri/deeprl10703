"""E2/E3 metric set on DEV: handoff behaviour, routing quality, paired bootstrap.

Comparators on identical questions:
  small alone  -- main1_eval.py with no adapter
  big alone    -- main1_dev_refs.py, through the frozen server
  same-rate random routing -- route the same fraction at random

As in Week 5, the random comparator appears twice on purpose: an empirical
distribution over 1,000 draws for the headline range, and a per-question
expectation for the paired bootstrap, because resampling both the questions and
the routing coin would mix two sources of variance.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, RUNS, TABLES, read_jsonl

B_BOOT, N_DRAWS, SEED = 10_000, 1_000, 20261118


def paired(a_c, b_c, a_k, b_k, rng):
    n = len(a_c)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    da = (a_c[idx].mean(1) - b_c[idx].mean(1)) * 100.0
    dk = a_k[idx].mean(1) - b_k[idx].mean(1)
    q = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return (float(da.mean()), *q(da)), (float(dk.mean()), *q(dk))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", required=True,
                    help="comma-separated run-names evaluated with main1_eval.py")
    ap.add_argument("--base", default="base", help="run-name of the small-alone eval")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--tag", default="e2")
    args = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    main_rows, judge_rows, rand_rows, paired_rows, fmt_rows = [], [], [], [], []

    for ds in ("gsm8k", "math"):
        base = {r["id"]: r for r in read_jsonl(RUNS / f"eval_{args.base}_{ds}.jsonl")}
        big = {r["id"]: r for r in read_jsonl(RUNS / f"devref_big_{ds}_{args.n}.jsonl")}
        ids = sorted(set(base) & set(big))
        sc = np.array([base[i]["correct"] for i in ids], float)
        st = np.array([base[i]["small_tokens"] for i in ids], float)
        bc = np.array([big[i]["correct"] for i in ids], float)
        bt = np.array([big[i]["big_tokens"] for i in ids], float)
        small_cost, big_cost = st, bt * C_BIG_BIG
        main_rows += [
            {"dataset": ds, "system": "small alone", "handoff_rate_pct": 0.0,
             "accuracy": round(100*sc.mean(), 2), "mean_cost": round(float(st.mean()), 1),
             "pct_of_big_alone": round(100*st.mean()/big_cost.mean(), 1), "n": len(ids)},
            {"dataset": ds, "system": "big alone", "handoff_rate_pct": 100.0,
             "accuracy": round(100*bc.mean(), 2),
             "mean_cost": round(float(big_cost.mean()), 1),
             "pct_of_big_alone": 100.0, "n": len(ids)}]

        for sysname in [s.strip() for s in args.systems.split(",") if s.strip()]:
            f = RUNS / f"eval_{sysname}_{ds}.jsonl"
            if not f.exists():
                print(f"[skip] {f} missing"); continue
            m = {r["id"]: r for r in read_jsonl(f)}
            ii = [i for i in ids if i in m]
            vc = np.array([m[i]["correct"] for i in ii], float)
            vk = np.array([m[i]["cost"] for i in ii], float)
            h = np.array([m[i]["handoff"] for i in ii], bool)
            at_start = sum(m[i]["handoff_at_start"] for i in ii)
            sc2 = np.array([base[i]["correct"] for i in ii], float)
            bc2 = np.array([big[i]["correct"] for i in ii], float)
            st2 = np.array([base[i]["small_tokens"] for i in ii], float)
            bt2 = np.array([big[i]["big_tokens"] for i in ii], float)
            r = float(h.mean())
            main_rows.append({"dataset": ds, "system": sysname,
                              "handoff_rate_pct": round(100*r, 2),
                              "accuracy": round(100*vc.mean(), 2),
                              "mean_cost": round(float(vk.mean()), 1),
                              "pct_of_big_alone": round(100*vk.mean()/(bt2*C_BIG_BIG).mean(), 1),
                              "n": len(ii)})
            fmt_rows.append({"dataset": ds, "system": sysname, "n": len(ii),
                             "handoffs": int(h.sum()),
                             "at_start": int(at_start),
                             "mid_solution": int(h.sum()) - int(at_start),
                             "pct_at_start_of_handoffs":
                                 round(100.0*at_start/max(int(h.sum()), 1), 2)})
            wrong, right = ~sc2.astype(bool), sc2.astype(bool)
            p_w = 100.0*h[wrong].mean() if wrong.any() else float("nan")
            p_r = 100.0*h[right].mean() if right.any() else float("nan")
            judge_rows.append({"dataset": ds, "system": sysname,
                               "p_handoff_given_small_wrong": round(p_w, 2),
                               "p_handoff_given_small_right": round(p_r, 2),
                               "ratio": round(p_w/max(p_r, 1e-9), 2),
                               "difference": round(p_w - p_r, 2),
                               "binary_auc": round(((p_w/100)+(1-p_r/100))/2, 4),
                               "n_wrong": int(wrong.sum()), "n_right": int(right.sum())})
            # (c) same-rate random, empirical
            n2, k = len(ii), int(round(r*len(ii)))
            accs, costs = np.empty(N_DRAWS), np.empty(N_DRAWS)
            for j in range(N_DRAWS):
                mk = np.zeros(n2, bool); mk[rng.choice(n2, size=k, replace=False)] = True
                accs[j] = 100.0*np.where(mk, bc2, sc2).mean()
                costs[j] = (st2 + np.where(mk, bt2*C_BIG_BIG, 0.0)).mean()
            rand_rows.append({"dataset": ds, "system": sysname,
                              "handoff_rate_pct": round(100*r, 2), "n_routed": k,
                              "random_acc_mean": round(float(accs.mean()), 2),
                              "random_acc_lo95": round(float(np.percentile(accs, 2.5)), 2),
                              "random_acc_hi95": round(float(np.percentile(accs, 97.5)), 2),
                              "random_cost_mean": round(float(costs.mean()), 1),
                              "random_cost_lo95": round(float(np.percentile(costs, 2.5)), 1),
                              "random_cost_hi95": round(float(np.percentile(costs, 97.5)), 1),
                              "system_acc": round(100*vc.mean(), 2),
                              "system_cost": round(float(vk.mean()), 1)})
            # (d) paired bootstrap
            exp_c = (1-r)*sc2 + r*bc2
            exp_k = st2 + r*bt2*C_BIG_BIG
            for cname, cc, ck in [(f"same-rate random (r={100*r:.1f}%)", exp_c, exp_k),
                                  ("small alone", sc2, st2),
                                  ("big alone", bc2, bt2*C_BIG_BIG)]:
                (ma, la, ha), (mk_, lk, hk) = paired(vc, cc, vk, ck, rng)
                paired_rows.append({"dataset": ds, "system": sysname, "vs": cname,
                                    "d_accuracy": round(ma, 3),
                                    "d_acc_lo95": round(la, 3), "d_acc_hi95": round(ha, 3),
                                    "acc_ci_excludes_zero": bool(la > 0 or ha < 0),
                                    "d_cost": round(mk_, 1), "d_cost_lo95": round(lk, 1),
                                    "d_cost_hi95": round(hk, 1),
                                    "cost_ci_excludes_zero": bool(lk > 0 or hk < 0),
                                    "B": B_BOOT, "seed": SEED})

    for name, rows in [("main", main_rows), ("judgement", judge_rows),
                       ("random", rand_rows), ("paired", paired_rows),
                       ("handoff_where", fmt_rows)]:
        pd.DataFrame(rows).to_csv(TABLES / f"main1_{args.tag}_{name}.csv", index=False)
        print(f"wrote {TABLES/f'main1_{args.tag}_{name}.csv'}")
    print(); print(pd.DataFrame(main_rows).to_string(index=False))
    if judge_rows:
        print(); print(pd.DataFrame(judge_rows).to_string(index=False))


if __name__ == "__main__":
    main()
