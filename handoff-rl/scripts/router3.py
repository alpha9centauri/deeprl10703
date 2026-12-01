"""Week 2b Part B: Router 3 (sample agreement), Router 2+, and agreement AUC.

The kept answer is always the Week 1 greedy answer, so everything stays consistent
with the Week 1 handoff results. The extra samples are charged in full whether or
not the question is sent on, per the cost rule.

    keep        -> greedy_small_tokens + sample_tokens(k)
    big alone   -> greedy_small_tokens + sample_tokens(k) + big_tokens      * c_b
    handoff 25% -> greedy_small_tokens + sample_tokens(k) + h25_big_tokens  * c_b

Cross-fitting and the operating-point rule are Week 2's, with the same seed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CUTS, DATASETS, RAW, SCORED, TABLES, read_jsonl
from features import boxed_span
from routers import (
    FEATS, LAMBDAS, OPTS, SEED, evaluate, fit_models, halves, load, ok, r2_choice,
)

from math_verify import parse, verify
from sklearn.metrics import roc_auc_score

C_BS = (3.0, 5.0, 10.0)
KS = (2, 3, 4)


def boxed(text):
    sp = boxed_span(text)
    return None if sp is None or sp[1] <= sp[0] else text[sp[0]:sp[1]]


def equivalent(a, b, cache):
    if a is None or b is None:
        return False
    key = (a, b)
    if key in cache:
        return cache[key]
    try:
        r = bool(verify(parse("\\boxed{" + a + "}"), parse("\\boxed{" + b + "}")))
    except Exception:
        r = False
    cache[key] = r
    return r


def agreement_table(ds):
    greedy = {r["id"]: r for r in read_jsonl(RAW / f"small-{ds}.jsonl")}
    samp = {r["id"]: r for r in read_jsonl(RAW / f"small-samples4-{ds}.jsonl")}
    cache, rows = {}, []
    for qid, g in greedy.items():
        ga = boxed(g["output"])
        s = samp[qid]["samples"]
        agree = [equivalent(ga, boxed(x["text"]), cache) for x in s]
        toks = [x["gen_tokens"] for x in s]
        rec = {"id": qid, "greedy_has_box": int(ga is not None)}
        for k in KS:
            rec[f"agree_k{k}"] = float(sum(agree[:k])) / k
            rec[f"sample_tokens_k{k}"] = int(sum(toks[:k]))
        rows.append(rec)
    return pd.DataFrame(rows)


def base(ds):
    """Week 1 per-question correctness and token counts."""
    df = load(ds).reset_index(drop=True)          # features + correctness + tokens
    ag = agreement_table(ds)
    return df.merge(ag, on="id", validate="1:1")


def costs3(df, c_b, k):
    extra = df[f"sample_tokens_k{k}"]
    out = pd.DataFrame(index=df.index)
    out["small"] = df["small_tokens"] + extra
    out["big"] = df["small_tokens"] + extra + df["big_tokens"] * c_b
    for c in CUTS:
        out[f"h{c}"] = df["small_tokens"] + extra + df[f"h{c}_big_tokens"] * c_b
    return out


def thresholds(k):
    return [i / k for i in range(k + 1)] + [1.0 + 1e-9]


def router3(df, c_b, k, alt, acc_ref):
    s = df[f"agree_k{k}"].to_numpy()
    cost, okm = costs3(df, c_b, k), ok(df)
    inA = halves(df)
    curve, chosen = [], np.empty(len(df), dtype=object)
    for t in thresholds(k):
        ch = np.where(s >= t, "small", alt)
        a, c = evaluate(ch, cost, okm)
        curve.append({"param": t, "accuracy": a, "mean_cost": c})
    for fit, app in ((inA, ~inA), (~inA, inA)):
        ref = acc_ref[0] if fit is inA else acc_ref[1]
        best, bestt = None, None
        for t in thresholds(k):
            ch = np.where(s >= t, "small", alt)
            a, c = evaluate(ch[fit], cost[fit], okm[fit])
            key = (0, c) if a >= ref - 1.0 else (1, -a)
            if best is None or key < best:
                best, bestt = key, t
        chosen[app] = np.where(s[app] >= bestt, "small", alt)
    return pd.DataFrame(curve), chosen


def router2plus(df, c_b, acc_ref, norm):
    feats = FEATS + ["agree_k2"]
    X = df[feats].to_numpy(float)
    cost, okm = costs3(df, c_b, 2), ok(df)
    inA = halves(df)
    predA = fit_models(X, okm, ~inA)(inA)
    predB = fit_models(X, okm, inA)(~inA)
    oof = {o: np.empty(len(df)) for o in OPTS}
    for o in OPTS:
        oof[o][inA], oof[o][~inA] = predA[o], predB[o]
    curve, chosen = [], np.empty(len(df), dtype=object)
    for lam in LAMBDAS:
        ch = np.empty(len(df), dtype=object)
        for m in (inA, ~inA):
            ch[m] = r2_choice({o: oof[o][m] for o in OPTS}, cost[m], lam, norm)
        a, c = evaluate(ch, cost, okm)
        curve.append({"param": float(lam), "accuracy": a, "mean_cost": c})
    for fit, app in ((inA, ~inA), (~inA, inA)):
        ref = acc_ref[0] if fit is inA else acc_ref[1]
        best, bestlam = None, None
        for lam in LAMBDAS:
            ch = r2_choice({o: oof[o][fit] for o in OPTS}, cost[fit], lam, norm)
            a, c = evaluate(ch, cost[fit], okm[fit])
            key = (0, c) if a >= ref - 1.0 else (1, -a)
            if best is None or key < best:
                best, bestlam = key, lam
        chosen[app] = r2_choice({o: oof[o][app] for o in OPTS}, cost[app], bestlam, norm)
    return pd.DataFrame(curve), chosen


LBL = {"small": "keep greedy", "h25": "handoff 25%", "h50": "handoff 50%",
       "h75": "handoff 75%", "big": "big alone"}


def main():
    curves, ops, aucs, agstats = [], [], [], []
    for ds in DATASETS:
        df = base(ds)
        okm = ok(df)
        inA = halves(df)
        acc_ref = (100.0 * okm["big"][inA].mean(), 100.0 * okm["big"][~inA].mean())
        big_acc = 100.0 * okm["big"].mean()
        y = okm["small"].astype(int)
        for k in KS:
            aucs.append({"dataset": ds, "score": f"agreement k={k}",
                         "auc_greedy_small_is_right": round(
                             float(roc_auc_score(y, df[f"agree_k{k}"])), 4),
                         "n": len(df)})
            agstats.append({"dataset": ds, "k": k,
                            "mean_agreement": round(float(df[f"agree_k{k}"].mean()), 4),
                            "mean_sample_tokens": round(
                                float(df[f"sample_tokens_k{k}"].mean()), 1)})
        for c_b in C_BS:
            norm = float((df["big_tokens"] * c_b).mean())
            for k in KS:
                for tag, alt in (("3a", "big"), ("3b", "h25")):
                    name = f"Router {tag} (agreement k={k})"
                    cu, ch = router3(df, c_b, k, alt, acc_ref)
                    cu["dataset"], cu["router"], cu["c_b"] = ds, name, c_b
                    curves.append(cu)
                    a, c = evaluate(ch, costs3(df, c_b, k), okm)
                    ops.append(dict(dataset=ds, c_b=c_b, router=name,
                                    accuracy=round(a, 2), mean_cost=round(c, 1),
                                    pct_of_big_alone=round(100 * c / norm, 1),
                                    acc_minus_big_alone=round(a - big_acc, 2),
                                    choices=json.dumps({LBL[x]: int(v) for x, v in
                                                        pd.Series(ch).value_counts().items()})))
            cu, ch = router2plus(df, c_b, acc_ref, norm)
            cu["dataset"], cu["router"], cu["c_b"] = ds, "Router 2+ (agreement k=2)", c_b
            curves.append(cu)
            a, c = evaluate(ch, costs3(df, c_b, 2), okm)
            ops.append(dict(dataset=ds, c_b=c_b, router="Router 2+ (agreement k=2)",
                            accuracy=round(a, 2), mean_cost=round(c, 1),
                            pct_of_big_alone=round(100 * c / norm, 1),
                            acc_minus_big_alone=round(a - big_acc, 2),
                            choices=json.dumps({LBL[x]: int(v) for x, v in
                                                pd.Series(ch).value_counts().items()})))

    pd.concat(curves).to_csv(TABLES / "w2b_router3_curves.csv", index=False)
    pd.DataFrame(ops).to_csv(TABLES / "w2b_router3_operating_points.csv", index=False)
    pd.DataFrame(aucs).to_csv(TABLES / "w2b_agreement_auc.csv", index=False)
    pd.DataFrame(agstats).to_csv(TABLES / "w2b_agreement_stats.csv", index=False)
    print("wrote w2b_router3_curves / _operating_points / w2b_agreement_auc / _stats")
    print(f"split seed {SEED}")
    print(pd.DataFrame(aucs).to_string(index=False))
    print()
    print(pd.DataFrame(agstats).to_string(index=False))


if __name__ == "__main__":
    main()
