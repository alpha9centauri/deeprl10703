"""Week 2 steps 5 and 6: the two router baselines. CPU only.

Both routers decide after the small model has produced its complete answer, so
every option is charged the full small token count (see PREREG_week2.md):

    keep        -> small_tokens
    big alone   -> small_tokens + big_tokens      * c_b
    handoff c%  -> small_tokens + h{c}_big_tokens * c_b

"Big alone" as the comparison baseline stays the Week 1 system, which never runs
the small model: cost = big_tokens * c_b.

Everything is cross-fitted on two halves: a rule tuned on half A is applied only to
half B and vice versa, so no question is ever judged by a rule that saw it. For
Router 2 the half used for tuning lambda is scored with the model fit on the other
half, so neither the model nor lambda has seen the question it decides.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CUTS, DATASETS, ROOT, SCORED, TABLES, read_jsonl

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = 20261104                      # recorded split seed
FEATURES = ROOT / "results" / "features"
FEATS = ["mean_logprob", "min_logprob", "boxed_mean_logprob", "gen_tokens",
         "has_boxed", "hit_cap", "question_tokens"]
OPTS = ["small", "h25", "h50", "h75", "big"]
LABEL = {"small": "keep small", "h25": "handoff 25%", "h50": "handoff 50%",
         "h75": "handoff 75%", "big": "big alone"}
C_BS = (3.0, 5.0, 10.0)
PCTS = list(range(0, 101, 5))
LAMBDAS = np.logspace(-3, 1, 20)


def load(ds):
    f = pd.read_csv(FEATURES / f"{ds}.csv")
    small = {r["id"]: r for r in read_jsonl(SCORED / f"small-{ds}.jsonl")}
    big = {r["id"]: r for r in read_jsonl(SCORED / f"big-{ds}.jsonl")}
    hand = {c: {r["id"]: r for r in read_jsonl(SCORED / f"handoff{c}-{ds}.jsonl")}
            for c in CUTS}
    f["small_correct"] = f["id"].map(lambda i: bool(small[i]["correct"]))
    f["small_tokens"] = f["id"].map(lambda i: small[i]["gen_tokens"])
    f["big_correct"] = f["id"].map(lambda i: bool(big[i]["correct"]))
    f["big_tokens"] = f["id"].map(lambda i: big[i]["gen_tokens"])
    for c in CUTS:
        f[f"h{c}_correct"] = f["id"].map(lambda i, c=c: bool(hand[c][i]["correct"]))
        f[f"h{c}_big_tokens"] = f["id"].map(lambda i, c=c: hand[c][i]["big_tokens"])
    return f


def costs(df, c_b):
    out = pd.DataFrame(index=df.index)
    out["small"] = df["small_tokens"].astype(float)
    out["big"] = df["small_tokens"] + df["big_tokens"] * c_b
    for c in CUTS:
        out[f"h{c}"] = df["small_tokens"] + df[f"h{c}_big_tokens"] * c_b
    return out


def ok(df):
    out = pd.DataFrame(index=df.index)
    out["small"] = df["small_correct"]
    out["big"] = df["big_correct"]
    for c in CUTS:
        out[f"h{c}"] = df[f"h{c}_correct"]
    return out


def halves(df):
    rng = np.random.default_rng(SEED)
    ids = sorted(df["id"])
    perm = rng.permutation(len(ids))
    a = {ids[i] for i in perm[: len(ids) // 2]}
    return df["id"].isin(a).to_numpy()


def evaluate(choice, cost, okm):
    """Accuracy and mean cost of a per-question choice of option."""
    idx = np.arange(len(choice))
    acc = 100.0 * np.mean([okm.iloc[i][choice[i]] for i in idx])
    cst = float(np.mean([cost.iloc[i][choice[i]] for i in idx]))
    return acc, cst


# ---------------------------------------------------------------- Router 1
def r1_choice(score, thr, alt):
    return np.where(score >= thr, "small", alt)


def router1(df, c_b, score_col, alt, acc_ref):
    s = df[score_col].to_numpy()
    cost, okm = costs(df, c_b), ok(df)
    inA = halves(df)
    curve, chosen = [], np.empty(len(df), dtype=object)

    for p in PCTS:                      # curve: threshold from the other half
        ch = np.empty(len(df), dtype=object)
        for fit, app in ((inA, ~inA), (~inA, inA)):
            thr = np.percentile(s[fit], p)
            ch[app] = r1_choice(s[app], thr, alt)
        a, c = evaluate(ch, cost, okm)
        curve.append({"param": p, "accuracy": a, "mean_cost": c})

    for fit, app in ((inA, ~inA), (~inA, inA)):          # operating point
        best, bestkey = None, None
        ref = acc_ref[0] if fit is inA else acc_ref[1]
        for p in PCTS:
            thr = np.percentile(s[fit], p)
            ch = r1_choice(s, thr, alt)
            a, c = evaluate(ch[fit], cost[fit], okm[fit])
            qual = a >= ref - 1.0
            key = (0, c) if qual else (1, -a)
            if best is None or key < best:
                best, bestkey = key, (p, thr)
        p, thr = bestkey
        chosen[app] = r1_choice(s[app], thr, alt)
    return pd.DataFrame(curve), chosen


# ---------------------------------------------------------------- Router 2
def fit_models(X, okm, rows):
    """One logistic regression per option, fit on `rows`; returns predict fns."""
    mu, sd = X[rows].mean(0), X[rows].std(0)
    sd[sd == 0] = 1.0
    Z = (X[rows] - mu) / sd
    models = {}
    for o in OPTS:
        y = okm[o].to_numpy()[rows].astype(int)
        if y.min() == y.max():                 # degenerate: constant base rate
            models[o] = ("const", float(y.mean()))
        else:
            m = LogisticRegression(max_iter=2000)
            m.fit(Z, y)
            models[o] = ("lr", m)
    def predict(rows2):
        Z2 = (X[rows2] - mu) / sd
        out = {}
        for o, (kind, m) in models.items():
            out[o] = (np.full(Z2.shape[0], m) if kind == "const"
                      else m.predict_proba(Z2)[:, 1])
        return out
    return predict


def r2_choice(preds, cost_rows, lam, norm):
    n = len(next(iter(preds.values())))
    sc = np.stack([preds[o] - lam * cost_rows[o].to_numpy() / norm for o in OPTS])
    return np.array(OPTS, dtype=object)[sc.argmax(0)]


def router2(df, c_b, acc_ref, norm):
    X = df[FEATS].to_numpy(float)
    cost, okm = costs(df, c_b), ok(df)
    inA = halves(df)
    # out-of-fold predictions: half A scored by the model fit on B, and vice versa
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
            qual = a >= ref - 1.0
            key = (0, c) if qual else (1, -a)
            if best is None or key < best:
                best, bestlam = key, lam
        chosen[app] = r2_choice({o: oof[o][app] for o in OPTS}, cost[app], bestlam, norm)
    auc = roc_auc_score(okm["small"].astype(int), oof["small"])
    return pd.DataFrame(curve), chosen, float(auc)


def main():
    curve_rows, op_rows, auc_rows = [], [], []
    for ds in DATASETS:
        df = load(ds).reset_index(drop=True)
        inA = halves(df)
        okm = ok(df)
        acc_ref = (100.0 * okm["big"][inA].mean(), 100.0 * okm["big"][~inA].mean())
        for c_b in C_BS:
            cost = costs(df, c_b)
            big_alone_cost = float((df["big_tokens"] * c_b).mean())
            big_alone_acc = 100.0 * okm["big"].mean()
            small_acc = 100.0 * okm["small"].mean()
            small_cost = float(df["small_tokens"].mean())

            specs = [("Router 1a (boxed logprob -> big)", "boxed_mean_logprob", "big"),
                     ("Router 1b (boxed logprob -> h25)", "boxed_mean_logprob", "h25"),
                     ("Router 1a (mean logprob -> big)", "mean_logprob", "big"),
                     ("Router 1b (mean logprob -> h25)", "mean_logprob", "h25")]
            for name, col, alt in specs:
                cu, ch = router1(df, c_b, col, alt, acc_ref)
                cu["dataset"], cu["router"], cu["c_b"] = ds, name, c_b
                curve_rows.append(cu)
                a, c = evaluate(ch, cost, okm)
                op_rows.append(dict(dataset=ds, c_b=c_b, router=name, accuracy=round(a, 2),
                                    mean_cost=round(c, 1),
                                    pct_of_big_alone=round(100 * c / big_alone_cost, 1),
                                    acc_minus_big_alone=round(a - big_alone_acc, 2),
                                    choices=json.dumps({LABEL[k]: int(v) for k, v in
                                                        pd.Series(ch).value_counts().items()})))
            cu, ch, auc = router2(df, c_b, acc_ref, big_alone_cost)
            cu["dataset"], cu["router"], cu["c_b"] = ds, "Router 2 (supervised)", c_b
            curve_rows.append(cu)
            a, c = evaluate(ch, cost, okm)
            op_rows.append(dict(dataset=ds, c_b=c_b, router="Router 2 (supervised)",
                                accuracy=round(a, 2), mean_cost=round(c, 1),
                                pct_of_big_alone=round(100 * c / big_alone_cost, 1),
                                acc_minus_big_alone=round(a - big_alone_acc, 2),
                                choices=json.dumps({LABEL[k]: int(v) for k, v in
                                                    pd.Series(ch).value_counts().items()})))
            if c_b == 5.0:
                auc_rows.append({"dataset": ds, "auc_small_alone_is_right": round(auc, 4),
                                 "n": len(df), "split_seed": SEED})
            # reference rows
            op_rows.append(dict(dataset=ds, c_b=c_b, router="small alone (reference)",
                                accuracy=round(small_acc, 2), mean_cost=round(small_cost, 1),
                                pct_of_big_alone=round(100 * small_cost / big_alone_cost, 1),
                                acc_minus_big_alone=round(small_acc - big_alone_acc, 2),
                                choices=json.dumps({"keep small": len(df)})))
            op_rows.append(dict(dataset=ds, c_b=c_b, router="big alone (reference)",
                                accuracy=round(big_alone_acc, 2),
                                mean_cost=round(big_alone_cost, 1), pct_of_big_alone=100.0,
                                acc_minus_big_alone=0.0,
                                choices=json.dumps({"big alone": len(df)})))

    pd.concat(curve_rows).to_csv(TABLES / "w2_router_curves.csv", index=False)
    pd.DataFrame(op_rows).to_csv(TABLES / "w2_operating_points.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(TABLES / "w2_router2_auc.csv", index=False)
    for f in ("w2_router_curves", "w2_operating_points", "w2_router2_auc"):
        print(f"wrote {TABLES/f}.csv")
    print(f"split seed: {SEED}")


if __name__ == "__main__":
    main()
