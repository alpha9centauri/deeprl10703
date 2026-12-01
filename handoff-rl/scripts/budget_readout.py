"""Week 2b Part A: best accuracy reachable under a fixed cost budget. CPU only.

Budgets are 40/60/80/100% of big alone's mean cost at c_b = 5, per dataset. For a
swept method the readout is the best accuracy among its curve points at or under
the budget, with no interpolation; "none" when no point fits. For a fixed point it
is that point's accuracy when it fits, "none" otherwise.

The swept rows pick the threshold or lambda with hindsight on the whole dataset.
For Router 2 a cross-fitted row is also produced: on each half the best lambda
under the budget *on that half* is chosen and applied to the other half, then the
two applied halves are pooled, so the selection never sees the question it decides.
Its realised cost is reported too, since a lambda chosen on one half can land above
the budget on the other.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TABLES
from routers import LAMBDAS, OPTS, costs, evaluate, fit_models, halves, load, ok, r2_choice

FRACS = (0.40, 0.60, 0.80, 1.00)
C_B = 5.0
FIXED_ORDER = ["small alone", "handoff 25%", "handoff 50%", "handoff 75%", "big alone",
               "best-case ceiling"]


def budgets(points, ds):
    big = points[(points.dataset == ds) & (points.strategy == "big alone")].iloc[0]
    return {f"{int(f*100)}%": float(big.mean_cost) * f for f in FRACS}


def router2_crossfit(ds, buds):
    df = load(ds).reset_index(drop=True)
    cost, okm = costs(df, C_B), ok(df)
    inA = halves(df)
    X = df[[c for c in ("mean_logprob", "min_logprob", "boxed_mean_logprob",
                        "gen_tokens", "has_boxed", "hit_cap", "question_tokens")]].to_numpy(float)
    norm = float((df["big_tokens"] * C_B).mean())
    predA = fit_models(X, okm, ~inA)(inA)
    predB = fit_models(X, okm, inA)(~inA)
    oof = {o: np.empty(len(df)) for o in OPTS}
    for o in OPTS:
        oof[o][inA], oof[o][~inA] = predA[o], predB[o]

    out = {}
    for name, B in buds.items():
        ch, feasible = np.empty(len(df), dtype=object), True
        for fit, app in ((inA, ~inA), (~inA, inA)):
            best = None
            for lam in LAMBDAS:
                c_ = r2_choice({o: oof[o][fit] for o in OPTS}, cost[fit], lam, norm)
                a, c = evaluate(c_, cost[fit], okm[fit])
                if c <= B and (best is None or a > best[0]):
                    best = (a, lam)
            if best is None:
                feasible = False
                break
            ch[app] = r2_choice({o: oof[o][app] for o in OPTS}, cost[app], best[1], norm)
        if not feasible:
            out[name] = (None, None)
        else:
            a, c = evaluate(ch, cost, okm)
            out[name] = (a, c)
    return out


def main():
    points = pd.read_csv(TABLES / "strategy_points.csv")
    curves = [pd.read_csv(TABLES / "w2_router_curves.csv")]
    extra = TABLES / "w2b_router3_curves.csv"
    if extra.exists():
        curves.append(pd.read_csv(extra))
    cur = pd.concat(curves, ignore_index=True)
    cur = cur[cur.c_b == C_B]

    rows = []
    for ds in ("gsm8k", "math500"):
        buds = budgets(points, ds)
        for strat in FIXED_ORDER:
            p = points[(points.dataset == ds) & (points.strategy == strat)]
            if p.empty:
                continue
            p = p.iloc[0]
            r = {"dataset": ds, "method": strat, "kind": "fixed point",
                 "method_cost": round(float(p.mean_cost), 1)}
            for name, B in buds.items():
                r[f"budget_{name}"] = (round(float(p.accuracy), 2)
                                       if float(p.mean_cost) <= B else "none")
            rows.append(r)

        for m in sorted(cur[cur.dataset == ds].router.unique()):
            g = cur[(cur.dataset == ds) & (cur.router == m)]
            r = {"dataset": ds, "method": m, "kind": "swept (hindsight)",
                 "method_cost": round(float(g.mean_cost.min()), 1)}
            for name, B in buds.items():
                f = g[g.mean_cost <= B]
                r[f"budget_{name}"] = round(float(f.accuracy.max()), 2) if len(f) else "none"
            rows.append(r)

        cf = router2_crossfit(ds, buds)
        r = {"dataset": ds, "method": "Router 2 (supervised)", "kind": "cross-fitted",
             "method_cost": ""}
        for name, _ in buds.items():
            a, c = cf[name]
            r[f"budget_{name}"] = "none" if a is None else round(a, 2)
        rows.append(r)
        r2 = {"dataset": ds, "method": "Router 2 (supervised) realised cost",
              "kind": "cross-fitted cost", "method_cost": ""}
        for name, _ in buds.items():
            a, c = cf[name]
            r2[f"budget_{name}"] = "none" if c is None else round(c, 1)
        rows.append(r2)

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "w2b_budget_readout.csv", index=False)
    print(f"wrote {TABLES/'w2b_budget_readout.csv'}")
    for ds in ("gsm8k", "math500"):
        b = budgets(points, ds)
        print(f"\n=== {ds}  budgets: " +
              ", ".join(f"{k}={v:.1f}" for k, v in b.items()) + " ===")
        print(out[out.dataset == ds].drop(columns=["dataset"]).to_string(index=False))


if __name__ == "__main__":
    main()
