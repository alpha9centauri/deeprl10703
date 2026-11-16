"""Baseline: random cost-matched routing. CPU only.

The control every learned router has to beat. A router that sends a p-fraction of
questions to the expensive model at random, with no signal at all, traces a
straight line on the cost-accuracy plane. Any router whose operating point sits on
or below that line has learned nothing of value: the same accuracy was available by
flipping a coin.

Two variants, and the distinction is the whole point:

  blind     the decision is made BEFORE anything is generated, so a question sent
            to the big model never pays for small tokens:
                cost = (1-p) * small_tokens + p * c_b * big_tokens
            The line runs from `small alone` to `big alone` and is the strictly
            stronger control. This is the line the project's routers must beat to
            justify generating the small answer before deciding at all.

  posthoc   the decision is made AFTER the small model has finished, which is the
            protocol the project's routers actually run under (PREREG_week2.md:
            every small token is charged, discarded or not):
                cost = small_tokens + p * c_b * big_tokens
            The line runs from `small alone` to small+big. Beating this only shows
            a router beats coin-flipping within its own protocol.

Both lines are computed as exact expectations. Accuracy and cost are each linear in
p, so there is no sampling noise to average away:

    acc(p)  = (1-p) * acc_A  + p * acc_B
    cost(p) = (1-p) * cost_A + p * cost_B

`realization_sd` is separate and is reported because it matters: it is the standard
deviation of the accuracy a single random-routing run would actually show, with
each question's coin flipped independently. It is the noise floor below which no
claimed win over random routing means anything.

Post-hoc lines are also traced to each handoff cut. There is deliberately no blind
line to a handoff cut: a blind router committing to a handoff up front would pay
only for the small prefix, which is a different cost accounting than the recorded
runs use, and inventing it here would not be comparable to anything else in the
repo.

Operating points alone would be a misleading test. The Week 2 operating-point rule
is "cheapest point within 1 accuracy point of big alone", which drags every router
into the top-right corner of the plane, where the random line has already arrived
and there is no room left to win. So each router's whole cross-fitted CURVE is also
compared against the line, point by point, and the best gap over the curve is
reported. A router that beats the line anywhere is useful at that budget even if
its chosen operating point is not.

Outputs:
  tables/w4_random_routing.csv    the lines, swept over p for each c_b
  tables/w4_router_vs_random.csv  every router operating point and every
                                  majority-vote point against the blind line at
                                  equal cost, plus each router curve's best point
  tables/w4_curve_vs_random.csv   every router curve point against the line --
                                  the table that says whether any routing built so
                                  far has earned its keep at any budget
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
    """Exact expected accuracy/cost of routing a p-fraction from A to B."""
    q = (1 - p) * ok_a + p * ok_b                  # per-question success prob
    sd = 100.0 * np.sqrt(np.sum(q * (1 - q))) / len(q)
    return ((1 - p) * acc_a + p * acc_b,
            (1 - p) * cost_a + p * cost_b,
            sd)


def acc_at_cost(c, acc_a, cost_a, acc_b, cost_b):
    """Where the line sits at cost `c`. Returns (accuracy, p, in_range)."""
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
            # endpoint systems
            ok_small = okm["small"].to_numpy().astype(float)
            ok_big = okm["big"].to_numpy().astype(float)
            acc_small = 100.0 * ok_small.mean()
            acc_big = 100.0 * ok_big.mean()
            cost_small = float(cost["small"].mean())
            cost_big_alone = float((df["big_tokens"] * c_b).mean())   # never runs small
            cost_big_posthoc = float(cost["big"].mean())              # small + big

            endpoints[(ds, c_b)] = (acc_small, cost_small, acc_big,
                                    cost_big_alone, cost_big_posthoc)

            ends = [("blind", "small -> big", ok_big, acc_big, cost_big_alone)]
            ends += [("posthoc", "small -> big", ok_big, acc_big, cost_big_posthoc)]
            for c in CUTS:
                okh = okm[f"h{c}"].to_numpy().astype(float)
                ends.append(("posthoc", f"small -> handoff {c}%", okh,
                             100.0 * okh.mean(), float(cost[f"h{c}"].mean())))

            for variant, pair, ok_b, acc_b, cost_b in ends:
                for p in PS:
                    a, c_, sd = line(acc_small, cost_small, acc_b, cost_b,
                                     ok_small, ok_b, p)
                    line_rows.append({
                        "dataset": ds, "c_b": c_b, "variant": variant, "pair": pair,
                        "p": round(float(p), 2), "accuracy": round(a, 2),
                        "mean_cost": round(c_, 1), "realization_sd": round(sd, 3),
                        "n": n,
                    })

            # ---- every candidate system against the blind line at equal cost
            blind = (acc_small, cost_small, acc_big, cost_big_alone)
            posth = (acc_small, cost_small, acc_big, cost_big_posthoc)

            cands = [(r.router, r.accuracy, r.mean_cost, "router")
                     for _, r in ops[(ops.dataset == ds) & (ops.c_b == c_b)].iterrows()
                     if not r.router.endswith("(reference)")]
            if votes is not None:
                cands += [(r.method, r.accuracy, r.mean_cost, "majority vote")
                          for _, r in votes[votes.dataset == ds].iterrows()]

            for name, acc, mc, kind in cands:
                ba, bp, bin_ = acc_at_cost(mc, *blind)
                pa, pp, pin_ = acc_at_cost(mc, *posth)
                gap = acc - ba
                verdict = ("beats blind random" if bin_ and gap > 0 else
                           "LOSES to blind random" if bin_ else
                           "dearer than big alone" if bp > 1 else
                           "cheaper than small alone")
                cmp_rows.append({
                    "dataset": ds, "c_b": c_b, "kind": kind, "system": name,
                    "accuracy": round(acc, 2), "mean_cost": round(mc, 1),
                    "blind_random_acc_at_same_cost": round(ba, 2) if bin_ else None,
                    "gap_vs_blind": round(gap, 2) if bin_ else None,
                    "blind_p": round(bp, 3),
                    "posthoc_random_acc_at_same_cost": round(pa, 2) if pin_ else None,
                    "gap_vs_posthoc": round(acc - pa, 2) if pin_ else None,
                    "verdict": verdict,
                })

    # ---- each router's whole cross-fitted curve against the blind line
    curves = pd.read_csv(TABLES / "w2_router_curves.csv")
    for (ds, router, c_b), g in curves.groupby(["dataset", "router", "c_b"],
                                               sort=False):
        acc_s, cost_s, acc_b, cost_ba, _ = endpoints[(ds, float(c_b))]
        blind = (acc_s, cost_s, acc_b, cost_ba)
        for _, r in g.iterrows():
            ba, bp, bin_ = acc_at_cost(r.mean_cost, *blind)
            curve_rows.append({
                "dataset": ds, "c_b": c_b, "router": router, "param": r.param,
                "accuracy": round(r.accuracy, 2), "mean_cost": round(r.mean_cost, 1),
                "blind_random_acc_at_same_cost": round(ba, 2),
                "gap_vs_blind": round(r.accuracy - ba, 2),
                "blind_p": round(bp, 3), "in_range": bin_,
            })
    curve_df = pd.DataFrame(curve_rows)
    curve_df.to_csv(TABLES / "w4_curve_vs_random.csv", index=False)

    # best point on each curve, folded into the comparison table
    for (ds, router, c_b), g in curve_df.groupby(["dataset", "router", "c_b"],
                                                 sort=False):
        gi = g[g.in_range]
        if gi.empty:
            continue
        b = gi.loc[gi.gap_vs_blind.idxmax()]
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
    print(f"wrote {TABLES / 'w4_random_routing.csv'}")
    print(f"wrote {TABLES / 'w4_router_vs_random.csv'}")
    print(f"wrote {TABLES / 'w4_curve_vs_random.csv'}")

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
