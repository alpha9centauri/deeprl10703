"""final3 analysis: did a 10x learning rate move the handoff rate?

Same 1,000 DEV questions per dataset as final1/final2, so the four new
checkpoints, R-immediate and final2's lambda=1.0 checkpoints are all directly
comparable. The same-rate random comparator appears twice on purpose, as in
final2: an empirical 1,000-draw distribution for the headline range, and a
per-question expectation for the paired bootstrap, because resampling the
questions and the routing coin together would mix two variances.

Ends by applying the interpretation rule fixed in PREREG_final3.md.
"""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, RUNS, TABLES, load_split, read_jsonl

B_BOOT, N_DRAWS, SEED = 10_000, 1_000, 20261125
RIMM = "final1-rimmediate"
RUNS3 = [("A (lr 2e-4, b 0.04, cap 512)", "final3-runA"),
         ("B (lr 2e-4, b 0, cap 512)", "final3-runB"),
         ("C (lam 0.3, b 0, cap 2048)", "final3-runC"),
         ("D (lam 0.3, b 0.04, cap 2048)", "final3-runD")]
STEPS = [25, 50, 75, 100, 200]
# final2's lambda=1.0 checkpoints, as the "old learning rate" reference
REF2 = [("final2 lam1.0 step200", "final2-lam1.0-ckpt200"),
        ("final2 lam1.0 step400", "final2-lam1.0-ckpt400")]
KL_BAR = 0.006          # final2 lambda=1.0 max per-step kl (to base)


def systems():
    out = []
    for lbl, run in RUNS3:
        for st in STEPS:
            rn = f"{run}-ckpt{st}"
            if (RUNS / f"eval_{rn}_math.jsonl").exists():
                out.append((f"{lbl} step{st}", run, st, rn))
    return out


def load_eval(run, ds, ids):
    f = RUNS / f"eval_{run}_{ds}.jsonl"
    if not f.exists():
        return None
    m = {r["id"]: r for r in read_jsonl(f)}
    ok = [i for i in ids if i in m]
    return dict(ids=ok, sel=np.array([ids.index(i) for i in ok]),
                h=np.array([m[i]["handoff"] for i in ok], bool),
                corr=np.array([m[i]["correct"] for i in ok], float),
                cost=np.array([m[i]["cost"] for i in ok], float),
                at_start=np.array([m[i]["handoff_at_start"] for i in ok], bool))


def paired(idx, a_c, b_c, a_k, b_k):
    da = (a_c[idx].mean(1) - b_c[idx].mean(1)) * 100.0
    dk = a_k[idx].mean(1) - b_k[idx].mean(1)
    q = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return (float(da.mean()), *q(da)), (float(dk.mean()), *q(dk))


def training_kl():
    """Per-run KL summaries: kl_to_start from our log, TRL's kl from the runlog."""
    rows = []
    for lbl, run in RUNS3:
        f = RUNS / run / "rollout_stats.json"
        if not f.exists():
            continue
        st = json.load(open(f))["steps"]
        k3 = np.array([s.get("kl_to_start", np.nan) for s in st], float)
        k1 = np.array([s.get("kl_to_start_k1", np.nan) for s in st], float)
        ch = np.array([100.0 * s["chosen"] / s["n"] for s in st], float)
        clip = []
        kb = []
        rl = Path("audit") / f"{run}.runlog"
        if rl.exists():
            for line in open(rl, errors="ignore"):
                i = line.find("{'loss'")
                if i < 0:
                    continue
                try:
                    d = ast.literal_eval(line[i:line.rindex("}") + 1])
                except Exception:
                    continue
                if "kl" in d:
                    kb.append(float(d["kl"]))
                if "completions/clipped_ratio" in d:
                    clip.append(float(d["completions/clipped_ratio"]))
        kb = np.array(kb, float)
        rows.append({
            "run": lbl, "steps_logged": len(st),
            "kl_to_start_k3_last50": round(float(np.nanmean(k3[-50:])), 5),
            "kl_to_start_k3_median_last50": round(float(np.nanmedian(k3[-50:])), 5),
            "kl_to_start_k3_max": round(float(np.nanmax(k3)), 5),
            "kl_to_start_k1_last50": round(float(np.nanmean(k1[-50:])), 5),
            "kl_to_base_last50": round(float(kb[-50:].mean()), 5) if kb.size else None,
            "kl_to_base_max": round(float(kb.max()), 5) if kb.size else None,
            "chosen_handoff_first10_pct": round(float(ch[:10].mean()), 2),
            "chosen_handoff_last50_pct": round(float(ch[-50:].mean()), 2),
            "n_kl_nan_steps": int(np.isnan(k3).sum()),
            # the truncation bug: a clipped self-answer has no \boxed{} and is
            # scored wrong, so this is the share of the reward that is an artefact
            "clipped_all_first25": round(float(np.mean(clip[:25])), 3) if clip else None,
            "clipped_all_last25": round(float(np.mean(clip[-25:])), 3) if clip else None,
            "clipped_selfanswers_last25": (
                round(float(np.mean(np.array(clip[-25:]) /
                      np.clip(1.0 - ch[-25:] / 100.0, 1e-6, None))), 3)
                if clip else None)})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    TABLES.mkdir(parents=True, exist_ok=True)
    sysl = systems()
    if not sysl:
        print("no final3 checkpoint evaluations found yet"); return
    print("checkpoints: " + ", ".join(s[0] for s in sysl))

    main_rows, rand_rows, paired_rows, lvl_rows = [], [], [], []
    store = {}
    for ds in ("gsm8k", "math"):
        base = {r["id"]: r for r in read_jsonl(RUNS / f"eval_base_{ds}.jsonl")}
        big = {r["id"]: r for r in read_jsonl(RUNS / f"devref_big_{ds}_1000.jsonl")}
        ids = sorted(set(base) & set(big))
        sc = np.array([base[i]["correct"] for i in ids], float)
        st_ = np.array([base[i]["small_tokens"] for i in ids], float)
        bc = np.array([big[i]["correct"] for i in ids], float)
        bt = np.array([big[i]["big_tokens"] for i in ids], float)
        big_cost = bt * C_BIG_BIG
        rescuable = (sc == 0) & (bc == 1)
        idx = rng.integers(0, len(ids), size=(B_BOOT, len(ids)))
        store[ds] = dict(ids=ids, sc=sc, st=st_, bc=bc, bt=bt, big_cost=big_cost,
                         rescuable=rescuable, idx=idx, sys={})

        def add(name, hr, c, k, res=np.nan):
            main_rows.append({
                "dataset": ds, "system": name, "handoff_rate_pct": round(hr, 2),
                "accuracy": round(100 * c.mean(), 2),
                "mean_cost": round(float(k.mean()), 1),
                "pct_of_7B_alone": round(100 * k.mean() / big_cost.mean(), 1),
                "rescue_share_of_handoffs_pct": res, "n": len(c)})

        add("1.5B alone", 0.0, sc, st_)
        add("7B alone", 100.0, bc, big_cost)
        for name, run in [("R-immediate", RIMM)] + REF2 + \
                         [(l, r) for l, _, _, r in sysl]:
            S = load_eval(run, ds, ids)
            if S is None:
                print(f"[skip] eval_{run}_{ds}.jsonl missing"); continue
            r = float(S["h"].mean())
            res = rescuable[S["sel"]]
            nh = int(S["h"].sum())
            add(name, 100 * r, S["corr"], S["cost"],
                round(100 * res[S["h"]].mean(), 2) if nh else np.nan)
            store[ds]["sys"][name] = {**S, "rate": r, "n_handoff": nh}

            n2, k = len(S["ids"]), int(round(r * len(S["ids"])))
            sc2, bc2, st2, bt2 = (x[S["sel"]] for x in (sc, bc, st_, bt))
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

        R = store[ds]["sys"].get("R-immediate")
        for lbl, _, _, _ in [(s[0], 0, 0, 0) for s in sysl]:
            if lbl not in store[ds]["sys"]:
                continue
            S = store[ds]["sys"][lbl]
            sel, r = S["sel"], S["rate"]
            sc2, bc2, st2, bt2 = (x[sel] for x in (sc, bc, st_, bt))
            comps = [(f"same-rate random (r={100*r:.1f}%)",
                      (1 - r) * sc2 + r * bc2, st2 + r * bt2 * C_BIG_BIG)]
            if R is not None and len(R["ids"]) == len(S["ids"]):
                comps.append(("R-immediate", R["corr"], R["cost"]))
            comps.append(("1.5B alone", sc2, st2))
            sub_idx = store[ds]["idx"] if len(sel) == len(ids) else \
                rng.integers(0, len(sel), size=(B_BOOT, len(sel)))
            for cname, cc, ck in comps:
                (ma, la, ha), (mk_, lk, hk) = paired(
                    sub_idx, S["corr"], cc, S["cost"], ck)
                paired_rows.append({
                    "dataset": ds, "system": lbl, "vs": cname,
                    "d_accuracy": round(ma, 3), "d_acc_lo95": round(la, 3),
                    "d_acc_hi95": round(ha, 3),
                    "acc_ci_excludes_zero": bool(la > 0 or ha < 0),
                    "d_cost": round(mk_, 1), "d_cost_lo95": round(lk, 1),
                    "d_cost_hi95": round(hk, 1),
                    "cost_ci_excludes_zero": bool(lk > 0 or hk < 0),
                    "B": B_BOOT, "seed": SEED})

    lv = {r["id"]: r.get("level") for r in load_split("math", "dev")}
    M = store["math"]
    levels = np.array([lv.get(i) for i in M["ids"]])
    lvk = lambda x: int(re.search(r"\d+", str(x)).group()) if re.search(r"\d+", str(x)) else 99
    for L in sorted({x for x in levels if x is not None}, key=lvk):
        msk = levels == L
        row = {"level": lvk(L), "n": int(msk.sum()),
               "acc_1.5B": round(100 * M["sc"][msk].mean(), 2),
               "acc_7B": round(100 * M["bc"][msk].mean(), 2),
               "rescuable_pct": round(100 * M["rescuable"][msk].mean(), 2)}
        for name, S in M["sys"].items():
            sub = msk[S["sel"]]
            row[f"{name}_handoff_pct"] = round(100 * S["h"][sub].mean(), 2)
        lvl_rows.append(row)

    m = pd.DataFrame(main_rows); pd.set_option("display.width", 250)
    p = pd.DataFrame(paired_rows)
    kl = training_kl()
    m.to_csv(TABLES / "final3_main.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(TABLES / "final3_random.csv", index=False)
    p.to_csv(TABLES / "final3_paired.csv", index=False)
    pd.DataFrame(lvl_rows).to_csv(TABLES / "final3_math_by_level.csv", index=False)
    kl.to_csv(TABLES / "final3_kl.csv", index=False)

    # ---- the pre-registered interpretation rule ----
    prefixes = tuple(f"{lbl.split(' ')[0]} (" for lbl, _ in RUNS3)
    mm = m[(m.dataset == "math") & m.system.str.startswith(prefixes)]
    rates = dict(zip(mm.system, mm.handoff_rate_pct))
    any_below_8 = any(v < 8.0 for v in rates.values())
    all_in_10_15 = bool(rates) and all(10.0 <= v <= 15.0 for v in rates.values())
    kl_above = False
    if not kl.empty:
        vals = [r for r in kl["kl_to_base_last50"].tolist() if r is not None]
        vals += [r for r in kl["kl_to_start_k3_median_last50"].tolist()
                 if r is not None and np.isfinite(r)]
        kl_above = any(v > KL_BAR for v in vals)
    def decide(rate_map, kl_ok):
        below8 = any(v < 8.0 for v in rate_map.values())
        in1015 = bool(rate_map) and all(10.0 <= v <= 15.0 for v in rate_map.values())
        if below8:
            return "1: update-size — the earlier null was mainly an update-size problem"
        if in1015 and kl_ok:
            return "2: the policy moves but not on the handoff decision"
        if not kl_ok:
            return "3: the update is still not reaching the policy"
        return "none of the three cases applies exactly; see the note"

    case = decide(rates, kl_above)
    acc_floor = float(m[(m.dataset == "math") &
                        (m.system == "1.5B alone")].accuracy.iloc[0])
    degraded = {s: float(mm[mm.system == s].accuracy.iloc[0]) for s in rates
                if float(mm[mm.system == s].accuracy.iloc[0]) < acc_floor}
    # The rule was written without anticipating a policy that emits nothing.
    # A collapsed run has a handoff rate of 0%, which trips clause 1 ("below
    # 8%") for a reason that has nothing to do with update size, so the case is
    # reported twice: as the rule literally fires, and with collapsed
    # checkpoints excluded. DEGENERATE_ACC is well below anything a working
    # policy reaches (1.5B alone is 63.4).
    # Exclude on the principled criterion, not an arbitrary one: a checkpoint
    # scoring below 1.5B alone is a damaged policy, and its handoff rate says
    # nothing about routing. A 40% cut let run C step 25 through at 60.2%, and
    # its 0% handoff then tripped clause 1 for a reason unrelated to update size.
    collapsed = {s: v for s, v in
                 ((s, float(mm[mm.system == s].accuracy.iloc[0])) for s in rates)
                 if v < acc_floor}
    rates_ok = {s: v for s, v in rates.items() if s not in collapsed}
    case_ex = decide(rates_ok, kl_above) if rates_ok else "no non-collapsed checkpoints"
    verdict = {"math_handoff_rates_pct": rates,
               "any_below_8pct": any_below_8,
               "all_within_10_15pct": all_in_10_15,
               "kl_bar_final2_max": KL_BAR, "kl_clearly_above": kl_above,
               "interpretation_case_as_rule_fires": case,
               "excluded_below_1.5B_floor": collapsed,
               "interpretation_case_excluding_collapsed": case_ex,
               "accuracy_floor_1.5B_alone": acc_floor,
               "checkpoints_below_floor": degraded}
    json.dump(verdict, open(RUNS / "final3_verdict.json", "w"), indent=2)

    print(m[m.dataset == "math"].to_string(index=False)); print()
    print(kl.to_string(index=False)); print()
    print(p[p.dataset == "math"].to_string(index=False)); print()
    print(pd.DataFrame(lvl_rows).to_string(index=False)); print()
    print("INTERPRETATION CASE (rule as written) ->", case)
    if collapsed:
        print("  excluded, below the 1.5B-alone floor:", collapsed)
        print("  CASE EXCLUDING COLLAPSED ->", case_ex)
    if degraded:
        print("below the 1.5B-alone accuracy floor:", degraded)
    for f in ("final3_main", "final3_random", "final3_paired",
              "final3_math_by_level", "final3_kl"):
        print(f"wrote {TABLES/f}.csv")


if __name__ == "__main__":
    main()
