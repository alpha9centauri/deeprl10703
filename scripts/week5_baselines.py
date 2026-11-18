"""Week 5: the three standalone endpoints on the new splits, unbudgeted.

These are the Week 1 to 4 style baselines redrawn on the matched splits, with the
3B endpoint added. They are not the gateway's "always small" conditions: nothing
here is capped or checkpointed, so a cost column is weighted emitted tokens with no
budget. gateway_compare.py handles the budgeted conditions.

    python scripts/week5_baselines.py --split dev

Reads results/scored/<model>-<dataset>-<split>.jsonl, which score.py writes, and
requires the three models to cover the same questions so the differences are
paired. Bootstrap settings and the blind mixture grid come from gateway_compare.py.

For GSM8K it also runs the pool check from prereg/PROTOCOL.md on whichever split
was passed. The registered version of that check uses test; this is the same
comparison on an open split, which bounds the shift a little less tightly and
spends no test read.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, SCORED, SPLIT_DATASETS, TABLES, read_jsonl
from gateway import WEIGHTS
from gateway_compare import B, BOOT_SEED, DELTA, N_COEF, blind, interval, label, policies

ACCOUNTING = "week5_unbudgeted_weighted_tokens"
Z = 1.959964
# Week 1 on the canonical 1,319, from tables/baselines.csv. The 3B has no Week 1 run.
CANONICAL = {"small": (74.91, 1319), "large": (91.74, 1319)}


def load(key, dataset, split):
    path = SCORED / f"{key}-{dataset}-{split}.jsonl"
    if not path.exists():
        return None
    rows = sorted(read_jsonl(path), key=lambda r: r["id"])
    return {
        "key": key,
        "ids": [r["id"] for r in rows],
        "correct": np.array([bool(r["correct"]) for r in rows], float),
        "tokens": np.array([r["gen_tokens"] for r in rows], float),
        "cost": np.array([r["gen_tokens"] * WEIGHTS[key] for r in rows], float),
        "capped": np.array([r["finish_reason"] == "length" for r in rows], float),
        "levels": [r.get("level") for r in rows],
    }


def pool_check(dataset, split, conds):
    """Unpaired two-sample z against the Week 1 canonical accuracies."""
    out = []
    for key, (ref_acc, ref_n) in CANONICAL.items():
        c = conds.get(key)
        if dataset != "gsm8k" or c is None:
            continue
        p1, n1 = float(c["correct"].mean()), len(c["correct"])
        p2, n2 = ref_acc / 100.0, ref_n
        se = 100.0 * np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
        diff = 100.0 * p1 - ref_acc
        out.append({
            "dataset": dataset, "split": split, "model": key,
            "new_split_accuracy": round(100.0 * p1, 2), "new_split_n": n1,
            "canonical_accuracy": ref_acc, "canonical_n": ref_n,
            "difference": round(diff, 2), "se_of_difference": round(float(se), 2),
            "bound_95": round(float(Z * se), 2),
            "inside_bound": bool(abs(diff) <= Z * se),
            "registered_split": "test",
            "note": "unpaired z; the registered check uses test, this ran on " + split,
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="w5")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args()

    acc_rows, pair_rows, mix_rows, pool_rows, level_rows, ceil_rows = [], [], [], [], [], []

    for dataset in SPLIT_DATASETS:
        conds = {k: c for k in MODELS if (c := load(k, dataset, args.split))}
        if not conds:
            print(f"{dataset}: no scored runs for split {args.split}, skipping")
            continue
        ids = next(iter(conds.values()))["ids"]
        for k, c in conds.items():
            if c["ids"] != ids:
                raise SystemExit(f"{dataset}/{k} covers different questions than "
                                 f"{next(iter(conds))}; the models must share the split")
        n = len(ids)
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n, size=(B, n))      # shared, so the diffs are paired
        print(f"\n{dataset} {args.split}: {n} questions, {len(conds)} models, B={B}")

        boot = {k: 100.0 * c["correct"][idx].mean(axis=1) for k, c in conds.items()}
        for k, c in conds.items():
            lo, hi = interval(boot[k])
            acc_rows.append({
                "dataset": dataset, "split": args.split, "model": k,
                "model_id": MODELS[k], "n": n,
                "accuracy": round(100.0 * c["correct"].mean(), 2),
                "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                "ci_halfwidth": round((hi - lo) / 2, 2),
                "mean_gen_tokens": round(float(c["tokens"].mean()), 1),
                "p95_gen_tokens": round(float(np.percentile(c["tokens"], 95)), 1),
                "weight": WEIGHTS[k],
                "mean_cost": round(float(c["cost"].mean()), 1),
                "hit_cap_rate": round(float(c["capped"].mean()), 4),
                "cost_accounting": ACCOUNTING, "B": B, "boot_seed": BOOT_SEED,
            })
            if dataset == "math":
                lv = pd.DataFrame({"level": c["levels"], "correct": c["correct"]})
                for level, g in lv.groupby("level"):
                    level_rows.append({
                        "dataset": dataset, "split": args.split, "model": k,
                        "level": level, "n": len(g),
                        "accuracy": round(100.0 * g.correct.mean(), 2),
                    })

        keys = list(conds)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                d = boot[a] - boot[b]
                lo, hi = interval(d)
                ca, cb = conds[a]["correct"], conds[b]["correct"]
                n01 = int(np.sum((ca == 0) & (cb == 1)))
                n10 = int(np.sum((ca == 1) & (cb == 0)))
                p_d = (n01 + n10) / n
                pair_rows.append({
                    "dataset": dataset, "split": args.split, "model_a": a, "model_b": b,
                    "acc_a": round(100.0 * ca.mean(), 2),
                    "acc_b": round(100.0 * cb.mean(), 2),
                    "diff": round(100.0 * (ca.mean() - cb.mean()), 2),
                    "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                    "significant_at_05": bool(lo > 0 or hi < 0),
                    "cost_a": round(float(conds[a]["cost"].mean()), 1),
                    "cost_b": round(float(conds[b]["cost"].mean()), 1),
                    "discordance_rate": round(p_d, 4),
                    "n_for_80pct_power_at_1_point": int(np.ceil(N_COEF * p_d / (DELTA / 100) ** 2)),
                    "resolvable_at_current_n": round(100.0 * float(np.sqrt(N_COEF * p_d / n)), 2),
                    "n": n, "B": B, "boot_seed": BOOT_SEED,
                })

        ordered = sorted(conds, key=lambda k: conds[k]["cost"].mean())
        if len(ordered) >= 2:
            rosters = [("small+large", [ordered[0], ordered[-1]])]
            if len(ordered) == 3:
                rosters.append(("all three", ordered))
            ceil_boot = {}
            for roster, keys in rosters:
                okm = np.array([conds[k]["correct"] for k in keys])
                cost = np.array([conds[k]["cost"] for k in keys])
                right = okm.max(axis=0)
                # charged the cheapest model that got it right, and the strongest
                # model when none did, which is analyze.ceiling's rule
                cheapest = np.where(okm > 0, cost, np.inf).min(axis=0)
                charged = np.where(right > 0, cheapest, cost[-1])
                ceil_boot[roster] = 100.0 * right[idx].mean(axis=1)
                lo, hi = interval(ceil_boot[roster])
                ceil_rows.append({
                    "dataset": dataset, "split": args.split, "roster": roster,
                    "workers": "+".join(keys), "n": n,
                    "accuracy": round(100.0 * right.mean(), 2),
                    "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                    "mean_cost": round(float(charged.mean()), 1),
                    "best_single_accuracy": round(100.0 * max(
                        conds[k]["correct"].mean() for k in keys), 2),
                    "headroom_over_best_single": round(100.0 * (
                        right.mean() - max(conds[k]["correct"].mean() for k in keys)), 2),
                    "cost_accounting": ACCOUNTING, "B": B, "boot_seed": BOOT_SEED,
                })
            if len(ceil_rows) >= 2 and ceil_rows[-1]["roster"] == "all three":
                d = ceil_boot["all three"] - ceil_boot["small+large"]
                lo, hi = interval(d)
                ceil_rows[-1]["gain_over_small_large"] = round(
                    ceil_rows[-1]["accuracy"] - ceil_rows[-2]["accuracy"], 2)
                ceil_rows[-1]["gain_ci_low"] = round(lo, 2)
                ceil_rows[-1]["gain_ci_high"] = round(hi, 2)
                ceil_rows[-1]["medium_adds_headroom_at_05"] = bool(lo > 0)

        if len(conds) >= 2:
            for w in policies(ordered):
                acc = blind(w, conds, "correct")
                cost = blind(w, conds, "cost")
                lo, hi = interval(100.0 * acc[idx].mean(axis=1))
                mix_rows.append({
                    "dataset": dataset, "split": args.split, "policy": label(w),
                    **{f"p_{k}": round(v, 2) for k, v in w.items()},
                    "expected_accuracy": round(100.0 * acc.mean(), 2),
                    "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                    "expected_cost": round(float(cost.mean()), 1),
                    "cost_accounting": ACCOUNTING, "n": n,
                    "note": "analytic reference from the standalone outcomes",
                })

        pool_rows += pool_check(dataset, args.split, conds)

    written = []
    for name, rows in (("baselines", acc_rows), ("baseline_pairs", pair_rows),
                       ("baseline_mixtures", mix_rows), ("pool_check", pool_rows),
                       ("baseline_by_level", level_rows), ("ceiling", ceil_rows)):
        if rows:
            path = args.out_dir / f"{args.tag}_{name}.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            written.append(path)
    for p in written:
        print(f"wrote {p}")

    if acc_rows:
        acc = pd.DataFrame(acc_rows)
        for dataset, g in acc.groupby("dataset"):
            print(f"\n=== {dataset} {args.split}: standalone endpoints, unbudgeted ===")
            for _, r in g.sort_values("mean_cost").iterrows():
                print(f"  {r.model:7s} {r.accuracy:6.2f}  [{r.ci_low:6.2f}, {r.ci_high:6.2f}]"
                      f"  +/-{r.ci_halfwidth:4.2f}  {r.mean_gen_tokens:6.1f} tokens"
                      f"  cost {r.mean_cost:7.1f}  capped {100 * r.hit_cap_rate:.1f}%")

    if pair_rows:
        print("\n=== paired differences between endpoints ===")
        for r in pair_rows:
            mark = "" if r["significant_at_05"] else "   NOT significant"
            print(f"  {r['dataset']:7s} {r['model_a']:7s} vs {r['model_b']:7s} "
                  f"{r['diff']:+6.2f}  [{r['ci_low']:+6.2f}, {r['ci_high']:+6.2f}]"
                  f"  discordance {r['discordance_rate']:.3f}"
                  f"  resolvable {r['resolvable_at_current_n']:.2f} pt{mark}")

    if ceil_rows:
        print("\n=== routing headroom: correct if any model in the roster is ===")
        for r in ceil_rows:
            extra = ""
            if "gain_over_small_large" in r:
                mark = "real" if r["medium_adds_headroom_at_05"] else "not distinguishable"
                extra = (f"  adding 3B: {r['gain_over_small_large']:+5.2f} "
                         f"[{r['gain_ci_low']:+5.2f}, {r['gain_ci_high']:+5.2f}] {mark}")
            print(f"  {r['dataset']:7s} {r['roster']:12s} {r['accuracy']:6.2f}  "
                  f"over best single {r['headroom_over_best_single']:+5.2f}"
                  f"  cost {r['mean_cost']:7.1f}{extra}")

    if pool_rows:
        print("\n=== GSM8K pool check against the Week 1 canonical 1,319 ===")
        print("    (the registered check uses test; this is the same comparison on "
              f"{args.split})")
        for r in pool_rows:
            verdict = "inside" if r["inside_bound"] else "OUTSIDE"
            print(f"  {r['model']:7s} {r['new_split_accuracy']:6.2f} vs "
                  f"{r['canonical_accuracy']:6.2f}  diff {r['difference']:+5.2f}  "
                  f"bound +/-{r['bound_95']:4.2f}  {verdict}")


if __name__ == "__main__":
    main()
