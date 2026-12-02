"""The partner-side check, as in Amendment 2 of prereg/PREREG_PROBE.md.

    .venv/bin/python probe/partner.py --check   # dev halves stand in for dev and test
    .venv/bin/python probe/partner.py           # the one look at test

The 1.5B's end-of-answer probe and its 1.5B-only gain policy are rebuilt exactly as in
analyze.py. A probe on the 7B's state at the last prompt token predicts the 7B's
correctness. The cascade consults the 7B where the 1.5B looks likely to fail, and hands
off where the 1.5B's predicted correctness minus the 7B's falls below a threshold.
Writes results/full/partner_auroc.csv, partner_policies.csv and partner_tests.json.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analyze import (C_BIG, DATA, LAMBDAS, LAYERS, PRIMARY, RESULTS, Probe, boot, choose, halve,
                     load, policy_reward)

TAU1 = np.append(np.linspace(0, 1, 41), 1.01)
TAU2 = np.append(np.linspace(-1, 1, 81), 1.01)
TAU_GAIN = np.append(np.linspace(-1, 1, 401), 1.01)     # analyze.py's grid for the gain policy


def load_partner(split, ids):
    z = np.load(DATA / "probe" / "full" / f"partner_{split}.npz")
    assert list(z["ids"]) == ids
    return z["states"].astype(np.float32), z["prompt_tokens"].astype(float)


def cascade(env, p_s, p_l, prompt_tokens, tau1, tau2, lam, charged=True):
    consult = p_s < tau1
    hand = consult & (p_s - p_l < tau2)
    cost = np.where(hand, env.small_tokens + 5 * env.large_tokens, env.small_tokens)
    if charged:
        cost = cost + np.where(consult & ~hand, 5 * prompt_tokens, 0.0)
    correct = np.where(hand, env.large_correct, env.small_correct)
    return correct - lam * cost / C_BIG, consult.mean(), hand.mean()


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    parts, partner = {}, {}
    for s in ("train", "dev") if args.check else ("train", "dev", "test"):
        parts[s] = load(s)
        partner[s] = load_partner(s, parts[s][0].ids)
    if args.check:
        keep = np.random.default_rng(0).random(parts["dev"][0].n) < 0.5
        dev, pdev = parts["dev"], partner["dev"]
        parts["dev"], parts["test"] = halve(dev, keep), halve(dev, ~keep)
        partner["dev"] = tuple(a[keep] for a in pdev)
        partner["test"] = tuple(a[~keep] for a in pdev)
    out = RESULTS / ("check" if args.check else "full")
    env = {s: parts[s][0] for s in parts}
    hid = {s: parts[s][1]["end"] for s in parts}
    every = {s: np.ones(env[s].n, bool) for s in env}
    small = {s: env[s].small_correct.astype(int) for s in env}
    large = {s: env[s].large_correct.astype(int) for s in env}
    resc = {s: ((env[s].small_correct == 0) & (env[s].large_correct == 1)).astype(int) for s in env}

    # the 1.5B side, rebuilt as in analyze.py
    layers = {f"L{l}": (lambda x, k=k: x[:, k]) for k, l in enumerate(LAYERS)}
    (_, name, C, pr_s), _ = choose(hid["train"], small["train"], every["train"],
                                   hid["dev"], small["dev"], every["dev"], layers)
    get = layers[name]
    p_s = {s: pr_s(get(hid[s])) for s in env}
    q = Probe(C).fit(get(hid["train"]), large["train"])
    p_l15 = {s: q(get(hid[s])) for s in env}

    # the 7B's read of the prompt
    x7 = {s: partner[s][0] for s in env}
    (auc7, name7, C7, pr_l), rows = choose(x7["train"], large["train"], every["train"],
                                           x7["dev"], large["dev"], every["dev"], layers)
    get7 = layers[name7]
    p_l7 = {s: pr_l(get7(x7[s])) for s in env}
    r7 = Probe(C7).fit(get7(x7["train"]), resc["train"])
    auroc = pd.DataFrame(rows).assign(features="7B prompt state -> 7B correct")
    summary = {"7B_state_layer": name7, "C": C7, "dev_auroc_7B_correct": auc7,
               "test_auroc_7B_correct": roc_auc_score(large["test"], p_l7["test"]),
               "test_auroc_rescuable": roc_auc_score(resc["test"], r7(get7(x7["test"]))),
               "test_auroc_rescuable_from_cascade_score": roc_auc_score(resc["test"], p_l7["test"] - p_s["test"])}
    auroc.to_csv(out / "partner_auroc.csv", index=False)
    print(json.dumps(summary, indent=2))

    never = {s: {lam: env[s].answer_payoff(lam) for lam in LAMBDAS} for s in env}
    pol, test_reward = [], {}
    for lam in LAMBDAS:
        for charged in (True, False):
            dev = {(t1, t2): cascade(env["dev"], p_s["dev"], p_l7["dev"], partner["dev"][1],
                                     t1, t2, lam, charged)[0].mean() for t1 in TAU1 for t2 in TAU2}
            t1, t2 = max(dev, key=dev.get)
            r, consulted, handed = cascade(env["test"], p_s["test"], p_l7["test"], partner["test"][1],
                                           t1, t2, lam, charged)
            key = "cascade" if charged else "cascade_free_consult"
            test_reward[key, lam] = r
            pol.append({"policy": key, "lambda": lam, "tau1": t1, "tau2": t2, "dev_reward": dev[t1, t2],
                        "test_reward": r.mean(), "consulted": consulted, "handoff_rate": handed,
                        "test_gain_x100": 100 * (r - never["test"][lam]).mean()})
        gain_dev = {"end": p_s["dev"] - p_l15["dev"]}
        dev = [policy_reward(env["dev"], gain_dev, None, "after", t, lam)[0].mean() for t in TAU_GAIN]
        t = TAU_GAIN[int(np.argmax(dev))]
        r, rate = policy_reward(env["test"], {"end": p_s["test"] - p_l15["test"]}, None, "after", t, lam)
        test_reward["gain_1.5B_only", lam] = r
        pol.append({"policy": "gain_1.5B_only", "lambda": lam, "tau2": t, "dev_reward": max(dev),
                    "test_reward": r.mean(), "handoff_rate": rate,
                    "test_gain_x100": 100 * (r - never["test"][lam]).mean()})
    pol = pd.DataFrame(pol)
    pol.to_csv(out / "partner_policies.csv", index=False)
    print("\n" + pol.round(4).to_string(index=False))

    r = test_reward["cascade", PRIMARY]
    p1 = boot(r - never["test"][PRIMARY])
    p2 = boot(r - test_reward["gain_1.5B_only", PRIMARY])
    if p1["mean"] >= 3.0 and p2["lo"] > 0:
        verdict = "partner information unlocks the gain"
    elif p1["mean"] < 2.0 or p2["lo"] <= 0 <= p2["hi"]:
        verdict = "out of reach"
    else:
        verdict = "weak"
    tests = {**summary, "P1_cascade_minus_never": p1, "P2_cascade_minus_1.5B_only_gain": p2,
             "free_consult_minus_never": boot(test_reward["cascade_free_consult", PRIMARY] - never["test"][PRIMARY]),
             "verdict": verdict}
    (out / "partner_tests.json").write_text(json.dumps(tests, indent=2))
    print("\n" + json.dumps(tests, indent=2))


if __name__ == "__main__":
    main()
