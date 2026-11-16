"""Week 4: random cost-matched routing, the control a learned router has to beat.

Escalating a random p-fraction with no signal at all traces a straight line on the
cost-accuracy plane. Two variants, because when the decision is made changes what
it costs:

    blind     decided before anything is generated
              cost = (1-p) * small_tokens + p * big_tokens * c_b
    posthoc   decided once the small answer exists, the protocol routers.py runs
              cost = small_tokens       + p * big_tokens * c_b

Blind is the stronger control, running from small alone to big alone, and beating
it is what justifies generating the small answer before deciding at all. Post-hoc
lines are also traced to each handoff cut; there is no blind line to a cut, since a
blind router would pay for the prefix only and that is not how the runs were costed.

Accuracy and cost are both linear in p, so these are exact expectations, not
simulations. `realization_sd` is the SD of one run's accuracy with each question's
coin flipped independently.

Operating points are compared against the line, and so is every point of each
router's cross-fitted curve. The curve matters because the Week 2 operating-point
rule picks the cheapest point matching big-alone accuracy, which lands in the corner
where the line has already arrived, so operating points alone understate the routers.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CUTS, DATASETS, TABLES
from routers import C_BS, costs, load, ok

PS = np.arange(0, 101, 5) / 100.0


def line(acc_a, cost_a, acc_b, cost_b, ok_a, ok_b, p):
    """Expected accuracy, expected cost and one-run SD at mixing fraction p."""
    q = (1 - p) * ok_a + p * ok_b                      # per-question success prob
    sd = 100.0 * np.sqrt(np.sum(q * (1 - q))) / len(q)
    return ((1 - p) * acc_a + p * acc_b,
            (1 - p) * cost_a + p * cost_b,
            sd)


def acc_at_cost(c, acc_a, cost_a, acc_b, cost_b):
    """Where the line sits at cost `c`, as (accuracy, p, p is within [0, 1])."""
    if cost_b == cost_a:
        return acc_a, 0.0, False
    p = (c - cost_a) / (cost_b - cost_a)
    return acc_a + p * (acc_b - acc_a), p, bool(-1e-9 <= p <= 1 + 1e-9)


def main():
    line_rows, cmp_rows, curve_rows = [], [], []
    endpoints = {}

    try:
        votes = pd.read_csv(TABLES / "w4_selfconsistency.csv")
        votes = votes[votes.extractor == "math_verify"]
    except FileNotFoundError:
        votes = None
        print("note: tables/w4_selfconsistency.csv missing, skipping vote rows")

    ops = pd.read_csv(TABLES / "w2_operating_points.csv")

    for ds in DATASETS:
        df = load(ds).reset_index(drop=True)
        okm = ok(df)
        n = len(df)

        for c_b in C_BS:
            cost = costs(df, c_b)
            ok_small = okm["small"].to_numpy().astype(float)
            ok_big = okm["big"].to_numpy().astype(float)
            acc_small = 100.0 * ok_small.mean()
            acc_big = 100.0 * ok_big.mean()
            cost_small = float(cost["small"].mean())
            cost_big_alone = float((df["big_tokens"] * c_b).mean())   # never runs small
            cost_big_posthoc = float(cost["big"].mean())              # small + big

            endpoints[(ds, c_b)] = (acc_small, cost_small, acc_big,
                                    cost_big_alone, cost_big_posthoc)

            ends = [("blind", "small -> big", ok_big, acc_big, cost_big_alone),
                    ("posthoc", "small -> big", ok_big, acc_big, cost_big_posthoc)]
            for c in CUTS:
                okh = okm[f"h{c}"].to_numpy().astype(float)
                ends.append(("posthoc", f"small -> handoff {c}%", okh,
                             100.0 * okh.mean(), float(cost[f"h{c}"].mean())))

            for variant, pair, ok_b, acc_b, cost_b in ends:
                for p in PS:
                    acc, cst, sd = line(acc_small, cost_small, acc_b, cost_b,
                                        ok_small, ok_b, p)
                    line_rows.append({
                        "dataset": ds, "c_b": c_b, "variant": variant, "pair": pair,
                        "p": round(float(p), 2), "accuracy": round(acc, 2),
                        "mean_cost": round(cst, 1), "realization_sd": round(sd, 3),
                        "n": n,
                    })

            # ------------------------------- operating points against the line
            blind = (acc_small, cost_small, acc_big, cost_big_alone)
            posthoc = (acc_small, cost_small, acc_big, cost_big_posthoc)

            cands = [(r.router, r.accuracy, r.mean_cost, "router")
                     for _, r in ops[(ops.dataset == ds) & (ops.c_b == c_b)].iterrows()
                     if not r.router.endswith("(reference)")]
            if votes is not None:
                cands += [(r.method, r.accuracy, r.mean_cost, "majority vote")
                          for _, r in votes[votes.dataset == ds].iterrows()]

            for name, acc, mc, kind in cands:
                rand_acc, rand_p, on_line = acc_at_cost(mc, *blind)
                post_acc, _, on_posthoc = acc_at_cost(mc, *posthoc)
                gap = acc - rand_acc
                verdict = ("beats blind random" if on_line and gap > 0 else
                           "LOSES to blind random" if on_line else
                           "dearer than big alone" if rand_p > 1 else
                           "cheaper than small alone")
                cmp_rows.append({
                    "dataset": ds, "c_b": c_b, "kind": kind, "system": name,
                    "accuracy": round(acc, 2), "mean_cost": round(mc, 1),
                    "blind_random_acc_at_same_cost":
                        round(rand_acc, 2) if on_line else None,
                    "gap_vs_blind": round(gap, 2) if on_line else None,
                    "blind_p": round(rand_p, 3),
                    "posthoc_random_acc_at_same_cost":
                        round(post_acc, 2) if on_posthoc else None,
                    "gap_vs_posthoc": round(acc - post_acc, 2) if on_posthoc else None,
                    "verdict": verdict,
                })

    # ----------------------------------- whole router curves against the line
    curves = pd.read_csv(TABLES / "w2_router_curves.csv")
    for (ds, router, c_b), g in curves.groupby(["dataset", "router", "c_b"],
                                               sort=False):
        acc_s, cost_s, acc_b, cost_ba, _ = endpoints[(ds, float(c_b))]
        blind = (acc_s, cost_s, acc_b, cost_ba)
        for _, r in g.iterrows():
            rand_acc, rand_p, on_line = acc_at_cost(r.mean_cost, *blind)
            curve_rows.append({
                "dataset": ds, "c_b": c_b, "router": router, "param": r.param,
                "accuracy": round(r.accuracy, 2), "mean_cost": round(r.mean_cost, 1),
                "blind_random_acc_at_same_cost": round(rand_acc, 2),
                "gap_vs_blind": round(r.accuracy - rand_acc, 2),
                "blind_p": round(rand_p, 3), "in_range": on_line,
            })
    curve_df = pd.DataFrame(curve_rows)
    curve_df.to_csv(TABLES / "w4_curve_vs_random.csv", index=False)

    for (ds, router, c_b), g in curve_df.groupby(["dataset", "router", "c_b"],
                                                 sort=False):
        g = g[g.in_range]
        if g.empty:
            continue
        b = g.loc[g.gap_vs_blind.idxmax()]
        cmp_rows.append({
            "dataset": ds, "c_b": c_b, "kind": "router curve (best point)",
            "system": f"{router} @ param={b.param}",
            "accuracy": b.accuracy, "mean_cost": b.mean_cost,
            "blind_random_acc_at_same_cost": b.blind_random_acc_at_same_cost,
            "gap_vs_blind": b.gap_vs_blind, "blind_p": b.blind_p,
            "posthoc_random_acc_at_same_cost": None,
            "gap_vs_posthoc": None,
            "verdict": ("beats blind random" if b.gap_vs_blind > 0
                        else "LOSES to blind random"),
        })

    pd.DataFrame(line_rows).to_csv(TABLES / "w4_random_routing.csv", index=False)
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(TABLES / "w4_router_vs_random.csv", index=False)
    for f in ("w4_random_routing", "w4_router_vs_random", "w4_curve_vs_random"):
        print(f"wrote {TABLES/f}.csv")

    for ds in DATASETS:
        g = cmp_df[(cmp_df.dataset == ds) & (cmp_df.c_b == 5.0)]
        print(f"\n=== {ds}, c_b=5: against the blind random line at equal cost ===")
        print(f"  {'system':34s} {'acc':>7s} {'cost':>8s} {'random':>8s} {'gap':>7s}")
        for _, r in g.iterrows():
            ra = "   n/a" if pd.isna(r.blind_random_acc_at_same_cost) \
                 else f"{r.blind_random_acc_at_same_cost:8.2f}"
            gp = "    n/a" if pd.isna(r.gap_vs_blind) else f"{r.gap_vs_blind:+7.2f}"
            print(f"  {r.system:34s} {r.accuracy:7.2f} {r.mean_cost:8.1f} {ra} {gp}"
                  f"  {r.verdict}")

    print("\n=== does any router curve beat the blind line at ANY budget? ===")
    for ds in DATASETS:
        g = curve_df[(curve_df.dataset == ds) & (curve_df.c_b == 5.0) &
                     curve_df.in_range]
        wins = g[g.gap_vs_blind > 0]
        print(f"  {ds}: {len(wins)}/{len(g)} in-range curve points beat the line")
        if not wins.empty:
            b = wins.loc[wins.gap_vs_blind.idxmax()]
            print(f"    best: {b.router} @ param={b.param} -> {b.accuracy:.2f} at "
                  f"{b.mean_cost:.1f} vs random {b.blind_random_acc_at_same_cost:.2f} "
                  f"({b.gap_vs_blind:+.2f})")
        for router, gg in g.groupby("router", sort=False):
            b = gg.loc[gg.gap_vs_blind.idxmax()]
            print(f"    {router:34s} best gap {b.gap_vs_blind:+6.2f} "
                  f"at cost {b.mean_cost:7.1f} (acc {b.accuracy:.2f})")

    sd = pd.read_csv(TABLES / "w4_random_routing.csv")
    worst = sd.loc[sd.realization_sd.idxmax()]
    print(f"\nnoise floor: a single random-routing run's accuracy has SD up to "
          f"{worst.realization_sd:.2f} points ({worst.dataset}, p={worst.p}); "
          f"differences smaller than ~2 SD are not evidence of anything.")


if __name__ == "__main__":
    main()
