"""Paired bootstrap confidence intervals and a power analysis. CPU only.

Every accuracy in this repo has so far been a bare point estimate. On GSM8K's 1319
questions one question is 0.076 points, so differences of a point or two have been
getting discussed as though they were real. This script puts an interval on each
number and says which gaps survive.

The bootstrap is PAIRED, and that is the whole reason it is worth running: all
systems are evaluated on the same questions, so resampling questions (not systems)
and differencing within each resample cancels the shared question-difficulty
variance. A naive comparison of two independent CIs is far too conservative here --
overlapping intervals routinely hide a difference that is in fact significant,
because the systems succeed and fail on largely the same questions.

  B = 10000 resamples of question indices, with replacement
  one index matrix, shared by every system, so all differences are paired
  percentile intervals at 2.5 / 97.5

Systems covered: the five fixed strategies and the hindsight ceiling, the Week 2
routers at their cross-fitted operating points (recomputed here by calling
routers.router1 / routers.router2 directly, so nothing in routers.py changes), and
the majority-vote points from selfconsistency.py. c_b = 5 throughout, the project
default; the routers' choices depend on c_b, the fixed strategies' accuracies do not.

The power analysis uses the McNemar normal approximation for paired binary
outcomes. Only DISCORDANT questions -- where the two systems disagree -- carry
information about which is better, so the sample size needed to resolve a
difference of delta depends on the discordance rate p_d:

    n >= (z_0.975 + z_0.80)^2 * p_d / delta^2 = 7.849 * p_d / delta^2

reported for delta = 1 accuracy point. A pair that agrees on almost every question
needs few questions to separate; a pair that disagrees constantly needs many.

Outputs:
  tables/w4_bootstrap_ci.csv     per-system accuracy with CI
  tables/w4_bootstrap_pairs.csv  every pair: paired difference, CI, significance
  tables/w4_power.csv            discordance and required n per pair
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze
from common import CUTS, DATASETS, TABLES
from routers import (FEATS, OPTS, costs, fit_models, halves, load, ok, r1_choice,
                     r2_choice, router1, router2)

B = 10000
BOOT_SEED = 20261116          # distinct from the 20261104 cross-fitting split seed
C_B = 5.0                     # project default
ALPHA = 0.05
DELTA = 1.0                   # accuracy points we want to be able to resolve
Z_A, Z_B = 1.959964, 0.841621  # two-sided 0.05, power 0.80
N_COEF = (Z_A + Z_B) ** 2     # 7.849


def router_specs():
    return [("Router 1a (boxed logprob -> big)", "boxed_mean_logprob", "big"),
            ("Router 1b (boxed logprob -> h25)", "boxed_mean_logprob", "h25"),
            ("Router 1a (mean logprob -> big)", "mean_logprob", "big"),
            ("Router 1b (mean logprob -> h25)", "mean_logprob", "h25")]


# --------------------------------------------------------------------------
# Per-question choices at an arbitrary point on a router's cross-fitted curve.
# These mirror the curve branches of routers.router1 / routers.router2 exactly;
# main() asserts the recomputed accuracy matches tables/w2_router_curves.csv, so
# a drift from routers.py fails loudly instead of quietly changing a number.
# --------------------------------------------------------------------------
def r1_choices_at(df, score_col, alt, p):
    s = df[score_col].to_numpy()
    inA = halves(df)
    ch = np.empty(len(df), dtype=object)
    for fit, app in ((inA, ~inA), (~inA, inA)):
        ch[app] = r1_choice(s[app], np.percentile(s[fit], p), alt)
    return ch


def r2_choices_at(df, c_b, lam, norm):
    X = df[FEATS].to_numpy(float)
    okm, cost = ok(df), costs(df, c_b)
    inA = halves(df)
    predA = fit_models(X, okm, ~inA)(inA)
    predB = fit_models(X, okm, inA)(~inA)
    oof = {o: np.empty(len(df)) for o in OPTS}
    for o in OPTS:
        oof[o][inA], oof[o][~inA] = predA[o], predB[o]
    ch = np.empty(len(df), dtype=object)
    for m in (inA, ~inA):
        ch[m] = r2_choice({o: oof[o][m] for o in OPTS}, cost[m], lam, norm)
    return ch


def curve_gap_cis(ds, df, idx):
    """Bootstrap CI on each router curve's best gap over the blind random line.

    The line is not a fixed reference: its two endpoints are accuracies and costs
    measured on the same questions, so they are resampled inside every bootstrap
    replicate along with the router's own accuracy. That makes the interval a
    paired one on the gap itself, which is the quantity actually claimed.
    """
    okm, cost = ok(df), costs(df, C_B)
    ok_small = okm["small"].to_numpy().astype(float)
    ok_big = okm["big"].to_numpy().astype(float)
    c_small = cost["small"].to_numpy(float)
    c_big_alone = (df["big_tokens"] * C_B).to_numpy(float)

    try:
        cv = pd.read_csv(TABLES / "w4_curve_vs_random.csv")
    except FileNotFoundError:
        print("note: tables/w4_curve_vs_random.csv missing; run random_routing.py "
              "first to get curve-gap intervals")
        return []
    cv = cv[(cv.dataset == ds) & (cv.c_b == C_B) & cv.in_range]
    ref = pd.read_csv(TABLES / "w2_router_curves.csv")
    ref = ref[(ref.dataset == ds) & (ref.c_b == C_B)]

    out = []
    for router, g in cv.groupby("router", sort=False):
        b = g.loc[g.gap_vs_blind.idxmax()]
        param = b.param
        if router.startswith("Router 2"):
            norm = float(c_big_alone.mean())
            ch = r2_choices_at(df, C_B, param, norm)
        else:
            col = ("boxed_mean_logprob" if "boxed" in router else "mean_logprob")
            alt = "h25" if "h25" in router else "big"
            ch = r1_choices_at(df, col, alt, param)

        ok_r = np.array([float(okm.iloc[i][ch[i]]) for i in range(len(df))])
        c_r = np.array([cost.iloc[i][ch[i]] for i in range(len(df))], float)

        # self-check against the committed curve
        want = ref[(ref.router == router) &
                   (np.isclose(ref.param.astype(float), float(param)))]
        if want.empty:
            raise SystemExit(f"{ds}/{router}: param {param} not in w2_router_curves")
        got = 100.0 * ok_r.mean()
        if abs(got - float(want.iloc[0].accuracy)) > 0.01:
            raise SystemExit(
                f"{ds}/{router} @ {param}: recomputed curve accuracy {got:.4f} != "
                f"committed {float(want.iloc[0].accuracy):.4f}; the curve logic in "
                f"bootstrap_ci.py has drifted from routers.py")

        def gap(sel):
            a_r = 100.0 * ok_r[sel].mean(axis=-1)
            c_rr = c_r[sel].mean(axis=-1)
            a_s = 100.0 * ok_small[sel].mean(axis=-1)
            a_b = 100.0 * ok_big[sel].mean(axis=-1)
            c_s = c_small[sel].mean(axis=-1)
            c_b_ = c_big_alone[sel].mean(axis=-1)
            p = (c_rr - c_s) / (c_b_ - c_s)
            return a_r - (a_s + p * (a_b - a_s))

        obs = float(gap(np.arange(len(df))))
        boot = gap(idx)
        lo, hi = np.percentile(boot, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        out.append({
            "dataset": ds, "c_b": C_B, "router": router, "param": param,
            "accuracy": round(float(100.0 * ok_r.mean()), 2),
            "mean_cost": round(float(c_r.mean()), 1),
            "gap_vs_blind": round(obs, 2),
            "gap_ci_low": round(float(lo), 2), "gap_ci_high": round(float(hi), 2),
            "gap_sd": round(float(boot.std(ddof=1)), 3),
            "beats_random_at_05": bool(lo > 0),
            "n": len(df), "B": B, "boot_seed": BOOT_SEED,
        })
    return out


def systems_for(ds):
    """name -> (per-question correct 0/1, per-question cost), aligned on sorted id."""
    df = load(ds).sort_values("id").reset_index(drop=True)
    okm, cost = ok(df), costs(df, C_B)

    # The Week 1 strategies are charged under analyze.costs, which bills a handoff
    # only for the small PREFIX actually generated (small_tokens_before_cut). The
    # Week 2 routers are charged under routers.costs, which bills the FULL small
    # answer because the router only decides once it has seen it. Both are correct
    # for their own protocol and both are in the repo, so each row records which
    # one priced it; handoff and ceiling costs here therefore match
    # tables/strategy_points.csv rather than tables/w2_operating_points.csv.
    adf = analyze.per_dataset(ds).sort_values("id").reset_index(drop=True)
    if adf["id"].tolist() != df["id"].tolist():
        raise SystemExit(f"{ds}: analyze and routers views are not aligned on id")
    a_cost, a_ok = analyze.costs(adf, C_B), analyze.correctness(adf)
    out = {}

    out["small alone"] = (a_ok["small"].to_numpy().astype(int),
                          a_cost["small"].to_numpy(float), "week1_prefix")
    for c in CUTS:
        out[f"handoff {c}%"] = (a_ok[f"h{c}"].to_numpy().astype(int),
                                a_cost[f"h{c}"].to_numpy(float), "week1_prefix")
    out["big alone"] = (a_ok["big"].to_numpy().astype(int),
                        a_cost["big"].to_numpy(float), "week1_prefix")

    # hindsight ceiling: correct iff any option is correct, charged the cheapest
    # correct option (analyze.ceiling's rule)
    anyok = np.zeros(len(adf), dtype=int)
    ceil_cost = np.empty(len(adf))
    for i in range(len(adf)):
        cands = [a_cost.iloc[i][o] for o in OPTS if a_ok.iloc[i][o]]
        anyok[i] = int(bool(cands))
        ceil_cost[i] = min(cands) if cands else a_cost.iloc[i]["big"]
    out["best-case ceiling"] = (anyok, ceil_cost, "week1_prefix")

    # routers, at their cross-fitted operating points
    inA = halves(df)
    acc_ref = (100.0 * okm["big"][inA].mean(), 100.0 * okm["big"][~inA].mean())
    big_alone_cost = float((df["big_tokens"] * C_B).mean())
    for name, col, alt in router_specs():
        _, chosen = router1(df, C_B, col, alt, acc_ref)
        out[name] = (np.array([int(okm.iloc[i][chosen[i]]) for i in range(len(df))]),
                     np.array([cost.iloc[i][chosen[i]] for i in range(len(df))], float),
                     "week2_full_small")
    _, chosen, _ = router2(df, C_B, acc_ref, big_alone_cost)
    out["Router 2 (supervised)"] = (
        np.array([int(okm.iloc[i][chosen[i]]) for i in range(len(df))]),
        np.array([cost.iloc[i][chosen[i]] for i in range(len(df))], float),
        "week2_full_small")

    # majority-vote points
    try:
        v = pd.read_csv(TABLES / "w4_vote_percorrect.csv")
    except FileNotFoundError:
        print("note: tables/w4_vote_percorrect.csv missing; run selfconsistency.py "
              "first to include majority-vote systems")
        return df, out
    v = v[v.dataset == ds]
    ids = df["id"].tolist()
    for method, g in v.groupby("method"):
        g = g.set_index("id").reindex(ids)
        if g.correct.isna().any():
            raise SystemExit(f"{ds}/{method}: vote records do not cover every question")
        out[f"vote: {method}"] = (g.correct.to_numpy().astype(int),
                                  g.cost.to_numpy(float), "small_samples_only")
    return df, out


def main():
    ci_rows, pair_rows, power_rows, gap_rows = [], [], [], []

    for ds in DATASETS:
        df, sysd = systems_for(ds)
        n = len(df)
        names = list(sysd)
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n, size=(B, n))     # one matrix, shared -> paired

        print(f"\n{ds}: {n} questions, {len(names)} systems, B={B}, "
              f"one question = {100.0 / n:.3f} points")

        gap_rows += curve_gap_cis(ds, df, idx)

        # per-resample accuracy for every system, computed once
        boot = {}
        for name in names:
            correct = sysd[name][0]
            boot[name] = 100.0 * correct[idx].mean(axis=1)

        for name in names:
            correct, cost, acct = sysd[name]
            b = boot[name]
            lo, hi = np.percentile(b, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
            ci_rows.append({
                "dataset": ds, "system": name,
                "accuracy": round(100.0 * correct.mean(), 2),
                "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2),
                "ci_halfwidth": round(float(hi - lo) / 2, 2),
                "boot_sd": round(float(b.std(ddof=1)), 3),
                "mean_cost": round(float(cost.mean()), 1),
                "cost_accounting": acct,
                "n": n, "B": B, "c_b": C_B, "boot_seed": BOOT_SEED,
            })

        for i, a in enumerate(names):
            for bname in names[i + 1:]:
                ca, cb = sysd[a][0], sysd[bname][0]
                d = boot[a] - boot[bname]                  # paired differences
                lo, hi = np.percentile(d, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
                obs = 100.0 * (ca.mean() - cb.mean())
                sig = bool(lo > 0 or hi < 0)
                # McNemar discordance and required n
                n01 = int(np.sum((ca == 0) & (cb == 1)))
                n10 = int(np.sum((ca == 1) & (cb == 0)))
                p_d = (n01 + n10) / n
                n_req = N_COEF * p_d / (DELTA / 100.0) ** 2
                pair_rows.append({
                    "dataset": ds, "system_a": a, "system_b": bname,
                    "acc_a": round(100.0 * ca.mean(), 2),
                    "acc_b": round(100.0 * cb.mean(), 2),
                    "diff": round(obs, 2),
                    "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2),
                    "significant_at_05": sig,
                    "paired_sd": round(float(d.std(ddof=1)), 3),
                    "n": n, "B": B, "boot_seed": BOOT_SEED,
                })
                power_rows.append({
                    "dataset": ds, "system_a": a, "system_b": bname,
                    "n_a_right_b_wrong": n10, "n_a_wrong_b_right": n01,
                    "discordant": n01 + n10, "discordance_rate": round(p_d, 4),
                    "n_for_80pct_power_at_1_point": int(np.ceil(n_req)),
                    "current_n": n,
                    "current_n_sufficient": bool(n >= n_req),
                })

    ci = pd.DataFrame(ci_rows)
    pairs = pd.DataFrame(pair_rows)
    power = pd.DataFrame(power_rows)
    gaps = pd.DataFrame(gap_rows)
    if not gaps.empty:
        gaps.to_csv(TABLES / "w4_curve_gap_ci.csv", index=False)
    ci.to_csv(TABLES / "w4_bootstrap_ci.csv", index=False)
    pairs.to_csv(TABLES / "w4_bootstrap_pairs.csv", index=False)
    power.to_csv(TABLES / "w4_power.csv", index=False)
    files = ["w4_bootstrap_ci", "w4_bootstrap_pairs", "w4_power"]
    if not gaps.empty:
        files.append("w4_curve_gap_ci")
    for f in files:
        print(f"wrote {TABLES/f}.csv")

    for ds in DATASETS:
        print(f"\n=== {ds}: accuracy with 95% bootstrap CI (c_b={C_B:g}) ===")
        for _, r in ci[ci.dataset == ds].iterrows():
            print(f"  {r.system:34s} {r.accuracy:6.2f}  "
                  f"[{r.ci_low:6.2f}, {r.ci_high:6.2f}]  +/-{r.ci_halfwidth:4.2f}  "
                  f"cost {r.mean_cost:7.1f}")

    print("\n=== gaps that do NOT survive the paired bootstrap (p > 0.05) ===")
    ns = pairs[~pairs.significant_at_05]
    if ns.empty:
        print("  none: every pairwise gap is significant")
    else:
        for _, r in ns.iterrows():
            print(f"  {r.dataset:8s} {r.system_a:32s} vs {r.system_b:32s} "
                  f"{r['diff']:+6.2f}  [{r.ci_low:+6.2f}, {r.ci_high:+6.2f}]")

    if not gaps.empty:
        print("\n=== router curve best point vs the blind random line, with CI ===")
        print("    (the line's endpoints are resampled too, so this is a paired")
        print("     interval on the gap itself, not a gap against a fixed number)")
        for ds in DATASETS:
            print(f"  {ds}:")
            for _, r in gaps[gaps.dataset == ds].iterrows():
                mark = "significant" if r.beats_random_at_05 else "NOT significant"
                print(f"    {r.router:34s} {r.accuracy:6.2f} at {r.mean_cost:7.1f}  "
                      f"gap {r.gap_vs_blind:+5.2f}  "
                      f"[{r.gap_ci_low:+5.2f}, {r.gap_ci_high:+5.2f}]  {mark}")

    print("\n=== power: questions needed for 80% power at a 1-point difference ===")
    print("    Requirement scales with the pair's DISCORDANCE rate, so two systems")
    print("    that fail on the same questions separate cheaply and two unrelated")
    print("    ones do not. The pairs that matter are the near-ties.")
    for ds in DATASETS:
        g = power[power.dataset == ds]
        col = "n_for_80pct_power_at_1_point"
        lo = g.loc[g[col].idxmin()]
        worst = g.loc[g[col].idxmax()]
        enough = int(g.current_n_sufficient.sum())
        print(f"\n  {ds} (have n={worst.current_n}):")
        print(f"    median over all pairs  {int(g[col].median()):>7d}")
        print(f"    easiest pair           {lo[col]:>7d}  "
              f"({lo.system_a} vs {lo.system_b}, discordance {lo.discordance_rate:.3f})")
        print(f"    hardest pair           {worst[col]:>7d}  "
              f"({worst.system_a} vs {worst.system_b}, "
              f"discordance {worst.discordance_rate:.3f})")
        print(f"    pairs with enough questions: {enough}/{len(g)}")
        for a, b in (("Router 2 (supervised)", "big alone"),
                     ("Router 2 (supervised)", "Router 1a (boxed logprob -> big)"),
                     ("best-case ceiling", "big alone")):
            m = g[((g.system_a == a) & (g.system_b == b)) |
                  ((g.system_a == b) & (g.system_b == a))]
            if not m.empty:
                r = m.iloc[0]
                short = f"{a.split(' (')[0]} vs {b.split(' (')[0]}"
                print(f"    {short:34s} {r[col]:>7d}  "
                      f"(discordance {r.discordance_rate:.3f}"
                      f"{', have enough' if r.current_n_sufficient else ''})")


if __name__ == "__main__":
    main()
