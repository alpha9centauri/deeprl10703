"""The probe check: fit, choose on dev, and test once, as in prereg/PREREG_PROBE.md.

    .venv/bin/python probe/analyze.py --check   # dev halves stand in for dev and test
    .venv/bin/python probe/analyze.py           # the one look at test

Probes of the 1.5B's hidden states, and baselines on E1's logprob features, predict whether
its greedy answer is correct. Each becomes a restart-handoff policy in E1's environment,
either during the answer (t = 0 to 512) or after it. Writes results/full/probe_auroc.csv,
probe_policies.csv and probe_tests.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "e1"))
from common import DATA, RESULTS, read_jsonl
from env import CLIP, NEVER, STEP, Env, build

C_BIG = 3101.376
LAMBDAS = (0.1, 0.3, 1.0)
PRIMARY = 0.3
POINTS = (0, 64, 128, 256, 512)
LAYERS = (7, 14, 21, 28)
CS = (0.001, 0.01, 0.1, 1.0)
B, BOOT_SEED = 10_000, 20261202


def end_features(logprobs):
    """E1's six trajectory features over the whole answer."""
    lp = np.clip(np.asarray(logprobs, float), CLIP, 0.0)
    w = lp[-STEP:]
    return [lp.mean(), lp.min(), lp.std(), (lp < np.log(0.5)).mean(), w.mean(), np.log(len(lp))]


def load(split):
    small = read_jsonl(DATA / "full" / f"scored_small_{split}.jsonl")
    env = build(small, read_jsonl(DATA / "full" / f"scored_large_{split}.jsonl"), C_BIG)
    z = np.load(DATA / "probe" / "full" / f"{split}.npz")
    assert list(z["ids"]) == env.ids
    emb = np.load(DATA / "full" / f"embed_{split}.npy").astype(np.float32)
    assert json.loads((DATA / "full" / f"embed_{split}.ids.json").read_text()) == env.ids
    hidden = {p: z["states"][:, k].astype(np.float32) for k, p in enumerate(POINTS + ("end",))}
    base = {0: emb, "end": np.array([end_features(r["gen_logprobs"]) for r in small])}
    for p in POINTS[1:]:
        base[p] = np.nan_to_num(env.traj[:, p // STEP])
    # a decision at t needs the answer still running, as in E1; the end always exists
    avail = {p: env.available[:, p // STEP] & z["available"][:, k] for k, p in enumerate(POINTS)}
    avail["end"] = np.ones(env.n, bool)
    return env, hidden, base, avail


class Probe:
    """Standardize on train, then L2 logistic regression for P(1.5B correct)."""

    def __init__(self, C):
        self.C = C

    def fit(self, x, y):
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        self.lr = LogisticRegression(C=self.C, max_iter=3000).fit((x - self.mu) / self.sd, y)
        return self

    def __call__(self, x):
        return self.lr.predict_proba((x - self.mu) / self.sd)[:, 1]


def choose(xs_tr, y_tr, m_tr, xs_dev, y_dev, m_dev, options):
    """The option and C with the best dev AUROC; options maps a name to a column index."""
    rows, best = [], None
    for name, get in options.items():
        for C in CS:
            pr = Probe(C).fit(get(xs_tr)[m_tr], y_tr[m_tr])
            auc = roc_auc_score(y_dev[m_dev], pr(get(xs_dev)[m_dev]))
            rows.append({"option": name, "C": C, "dev_auroc": auc})
            if best is None or auc > best[0]:
                best = (auc, name, C, pr)
    return best, rows


def policy_reward(env, p, avail, kind, tau, lam):
    """Per-question reward of handing off at the first point where P(correct) < tau."""
    if kind == "after":
        hand = p["end"] < tau
        cost = np.where(hand, env.small_tokens + 5 * env.large_tokens, env.small_tokens)
        correct = np.where(hand, env.large_correct, env.small_correct)
        return correct - lam * cost / C_BIG, hand.mean()
    stop = np.full(env.n, NEVER)
    for t in POINTS[::-1]:
        stop = np.where(avail[t] & (p[t] < tau), t // STEP, stop)
    return env.outcome(stop, lam)[2], (stop != NEVER).mean()


def boot(delta):
    rng = np.random.default_rng(BOOT_SEED)
    means = delta[rng.integers(0, len(delta), (B, len(delta)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"mean": 100 * float(delta.mean()), "lo": 100 * float(lo), "hi": 100 * float(hi), "p": float(p)}


def halve(parts, keep):
    env, hid, base, avail = parts
    sub = Env(**{f: (getattr(env, f)[keep] if isinstance(getattr(env, f), np.ndarray) else getattr(env, f))
                 for f in env.__dataclass_fields__ if f != "ids"},
              ids=[i for i, k in zip(env.ids, keep) if k])
    cut = lambda d: {p: v[keep] for p, v in d.items()}
    return sub, cut(hid), cut(base), cut(avail)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    env, hid, base, avail = {}, {}, {}, {}
    for s in ("train", "dev") if args.check else ("train", "dev", "test"):
        env[s], hid[s], base[s], avail[s] = load(s)
    if args.check:
        keep = np.random.default_rng(0).random(env["dev"].n) < 0.5
        dev = (env["dev"], hid["dev"], base["dev"], avail["dev"])
        (env["dev"], hid["dev"], base["dev"], avail["dev"]) = halve(dev, keep)
        (env["test"], hid["test"], base["test"], avail["test"]) = halve(dev, ~keep)
    out = RESULTS / ("check" if args.check else "full")
    out.mkdir(parents=True, exist_ok=True)
    y = {s: env[s].small_correct.astype(int) for s in env}
    partner = {"7B_correct": {s: env[s].large_correct.astype(int) for s in env},
               "rescuable": {s: ((env[s].small_correct == 0) & (env[s].large_correct == 1)).astype(int)
                             for s in env}}

    auroc_rows, preds = [], {"hidden": {}, "logprob": {}, "gain": {}}
    for pt in POINTS + ("end",):
        m = {s: avail[s][pt] for s in env}
        for feat, xs in (("hidden", hid), ("logprob", base)):
            opts = ({f"L{l}": (lambda x, k=k: x[:, k]) for k, l in enumerate(LAYERS)}
                    if feat == "hidden" else {"e1": lambda x: x})
            (auc, name, C, pr), rows = choose(xs["train"][pt], y["train"], m["train"],
                                              xs["dev"][pt], y["dev"], m["dev"], opts)
            get = opts[name]
            preds[feat][pt] = {s: pr(get(xs[s][pt])) for s in env}
            test_auc = roc_auc_score(y["test"][m["test"]], preds[feat][pt]["test"][m["test"]])
            auroc_rows += [{"point": pt, "features": feat, **r} for r in rows]
            auroc_rows.append({"point": pt, "features": feat, "option": name, "C": C,
                               "dev_auroc": auc, "test_auroc": test_auc, "selected": True})
            print(f"{str(pt):>4} {feat:8} {name:4} C={C:<6} dev AUROC {auc:.3f}  test {test_auc:.3f}")
            if feat != "hidden":
                continue
            # Amendment 1: the partner's side, from the same states, layer and strength
            for target, yt in partner.items():
                q = Probe(C).fit(get(xs["train"][pt])[m["train"]], yt["train"][m["train"]])
                q_test = q(get(xs["test"][pt]))
                if target == "7B_correct":
                    p_large = {s: q(get(xs[s][pt])) for s in env}
                    preds["gain"][pt] = {s: preds[feat][pt][s] - p_large[s] for s in env}
                auroc_rows.append({"point": pt, "features": f"hidden->{target}", "option": name, "C": C,
                                   "test_auroc": roc_auc_score(yt["test"][m["test"]], q_test[m["test"]]),
                                   "selected": True})
    pd.DataFrame(auroc_rows).to_csv(out / "probe_auroc.csv", index=False)

    never = {s: {lam: env[s].answer_payoff(lam) for lam in LAMBDAS} for s in env}
    oracle = {s: {lam: np.maximum(never[s][lam], env[s].handoff_payoff(lam)[:, 0]) for lam in LAMBDAS}
              for s in env}
    taus = {"hidden": np.append(np.linspace(0, 1, 201), 1.01),
            "logprob": np.append(np.linspace(0, 1, 201), 1.01),
            "gain": np.append(np.linspace(-1, 1, 401), 1.01)}
    pol, test_reward = [], {}
    for feat in preds:
        for kind in ("during", "after"):
            for lam in LAMBDAS:
                p_dev = {pt: preds[feat][pt]["dev"] for pt in preds[feat]}
                dev = [policy_reward(env["dev"], p_dev, avail["dev"], kind, t, lam)[0].mean() for t in taus[feat]]
                tau = taus[feat][int(np.argmax(dev))]
                p_test = {pt: preds[feat][pt]["test"] for pt in preds[feat]}
                r, rate = policy_reward(env["test"], p_test, avail["test"], kind, tau, lam)
                test_reward[feat, kind, lam] = r
                gain = 100 * (r - never["test"][lam]).mean()
                ceiling = 100 * (oracle["test"][lam] - never["test"][lam]).mean()
                pol.append({"features": feat, "kind": kind, "lambda": lam, "tau": tau,
                            "dev_reward": max(dev), "test_reward": r.mean(), "test_handoff_rate": rate,
                            "test_gain_x100": gain, "oracle_gain_x100": ceiling,
                            "share_of_oracle": gain / ceiling if ceiling > 0 else None})
    pol = pd.DataFrame(pol)
    pol.to_csv(out / "probe_policies.csv", index=False)
    print("\n" + pol.round(4).to_string(index=False))

    prim = pol[(pol.features == "hidden") & (pol["lambda"] == PRIMARY)]
    kind = prim.loc[prim.dev_reward.idxmax(), "kind"]
    r_h = test_reward["hidden", kind, PRIMARY]
    tests = {"kind_chosen_on_dev": kind,
             "outcome1_hidden_minus_never": boot(r_h - never["test"][PRIMARY]),
             "outcome2_hidden_minus_logprob": boot(r_h - test_reward["logprob", kind, PRIMARY])}
    o1, o2 = tests["outcome1_hidden_minus_never"], tests["outcome2_hidden_minus_logprob"]
    if o1["mean"] >= 3.0 and o2["lo"] > 0:
        verdict = "go"
    elif o1["mean"] < 2.0 or (o2["lo"] <= 0 <= o2["hi"] and o2["mean"] < 1.0):
        verdict = "stop"
    else:
        verdict = "weak signal"
    tests["verdict"] = verdict
    gain = pol[(pol.features == "gain") & (pol["lambda"] == PRIMARY)]
    g_kind = gain.loc[gain.dev_reward.idxmax(), "kind"]
    tests["secondary_gain_policy"] = {"kind_chosen_on_dev": g_kind,
                                      "minus_never": boot(test_reward["gain", g_kind, PRIMARY] - never["test"][PRIMARY])}

    diag = []
    for pt in (0, "end"):
        d = pd.DataFrame({"p_small": preds["hidden"][pt]["test"], "small": env["test"].small_correct,
                          "large": env["test"].large_correct, "rescuable": partner["rescuable"]["test"]})
        d["fifth"] = pd.qcut(d.p_small, 5, labels=[1, 2, 3, 4, 5])
        t = d.groupby("fifth", observed=True)[["p_small", "small", "large", "rescuable"]].mean()
        diag.append(t.assign(point=pt, n=d.groupby("fifth", observed=True).size()).reset_index())
    diag = pd.concat(diag)
    diag.to_csv(out / "probe_diagnosis.csv", index=False)
    print("\n" + diag.round(3).to_string(index=False))
    (out / "probe_tests.json").write_text(json.dumps(tests, indent=2))
    print("\n" + json.dumps(tests, indent=2))


if __name__ == "__main__":
    main()
