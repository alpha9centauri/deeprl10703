"""The partner gate and the similarity test, as in prereg/PREREG_PARTNERS.md.

    .venv/bin/python partners/analyze.py

Actions: self (the 1.5B answers), 7B, code and deepseek, each a start-of-question handoff
costing only the partner's tokens. Probes on the 1.5B's question state (layer 21, last
prompt token) predict each action's correctness. A policy picks the action with the
highest predicted correctness minus lambda times its mean train cost. The gate is decided
on dev. Test is used once, for the descriptive measures. Writes
results/full/partners_tests.json, partners_pairings.csv and partners_subjects.csv.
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
from common import DATA, RESULTS, read_jsonl, split_path

C_BIG = 3101.376
LAMBDAS = (0.1, 0.3, 1.0)
PRIMARY = 0.3
LAYER = 2                  # index of layer 21 in the probe check's saved layers (7, 14, 21, 28)
CS = (0.001, 0.01, 0.1, 1.0)
NEW = ("code", "deepseek")
MENU = ("self", "7B", "code", "deepseek")
B, BOOT_SEED = 10_000, 20261202


def load(split):
    qs = read_jsonl(split_path("math", split))
    ids = [r["id"] for r in qs]
    def by_id(path):
        return {r["id"]: r for r in read_jsonl(path)}
    small = by_id(DATA / "full" / f"scored_small_{split}.jsonl")
    large = by_id(DATA / "full" / f"scored_large_{split}.jsonl")
    part = {p: by_id(DATA / "partners" / "full" / f"scored_{p}_{split}.jsonl") for p in NEW}
    correct = {"self": [small[i]["correct"] for i in ids], "7B": [large[i]["correct"] for i in ids],
               **{p: [part[p][i]["correct"] for i in ids] for p in NEW}}
    cost = {"self": [small[i]["gen_tokens"] for i in ids], "7B": [5 * large[i]["gen_tokens"] for i in ids],
            **{p: [5 * part[p][i]["gen_tokens"] for i in ids] for p in NEW}}
    z = np.load(DATA / "probe" / "full" / f"{split}.npz")
    order = {i: k for k, i in enumerate(z["ids"])}
    x = z["states"][[order[i] for i in ids], 0, LAYER].astype(np.float32)
    return {"ids": ids, "subject": np.array([r["subject"] for r in qs]), "x": x,
            "correct": {a: np.array(v, float) for a, v in correct.items()},
            "cost": {a: np.array(v, float) for a, v in cost.items()}}


class Probe:
    def __init__(self, C):
        self.C = C

    def fit(self, x, y):
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        self.lr = LogisticRegression(C=self.C, max_iter=3000).fit((x - self.mu) / self.sd, y)
        return self

    def __call__(self, x):
        return self.lr.predict_proba((x - self.mu) / self.sd)[:, 1]


def fit_probe(d, y):
    """C chosen on dev by AUROC; returns the fitted probe and its dev AUROC."""
    best = None
    for C in CS:
        pr = Probe(C).fit(d["train"]["x"], y["train"])
        auc = roc_auc_score(y["dev"], pr(d["dev"]["x"]))
        if best is None or auc > best[1]:
            best = (pr, auc)
    return best


def phi(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def boot(delta):
    rng = np.random.default_rng(BOOT_SEED)
    means = delta[rng.integers(0, len(delta), (B, len(delta)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"mean": 100 * float(delta.mean()), "lo": 100 * float(lo), "hi": 100 * float(hi), "p": float(p)}


def rewards(s, lam):
    return {a: s["correct"][a] - lam * s["cost"][a] / C_BIG for a in MENU}


def policy(s, p_hat, mean_cost, actions, lam):
    score = np.stack([p_hat[a] - lam * mean_cost[a] / C_BIG for a in actions], 1)
    pick = np.array(actions)[score.argmax(1)]
    r = rewards(s, lam)
    return np.choose(score.argmax(1), [r[a] for a in actions]), pick


def blind_mix(s, partner, cost):
    """Accuracy of handing a random share to the partner at the given mean cost."""
    c0, c1 = s["cost"]["self"].mean(), s["cost"][partner].mean()
    share = np.clip((cost - c0) / (c1 - c0), 0, 1)
    return (1 - share) * s["correct"]["self"].mean() + share * s["correct"][partner].mean(), share


def main():
    d = {s: load(s) for s in ("train", "dev", "test")}
    mean_cost = {a: d["train"]["cost"][a].mean() for a in MENU}
    probes, rescue_auc = {}, {}
    for a in MENU:
        probes[a], _ = fit_probe(d, {s: d[s]["correct"][a] for s in d})
    for a in MENU[1:]:
        y = {s: ((d[s]["correct"]["self"] == 0) & (d[s]["correct"][a] == 1)).astype(int) for s in d}
        pr, dev_auc = fit_probe(d, y)
        rescue_auc[a] = {"dev": dev_auc, "test": roc_auc_score(y["test"], pr(d["test"]["x"]))}
    p_hat = {s: {a: probes[a](d[s]["x"]) for a in MENU} for s in d}

    out = {"accuracy": {s: {a: 100 * d[s]["correct"][a].mean() for a in MENU} for s in ("dev", "test")},
           "mean_cost_train": mean_cost, "rescue_auroc": rescue_auc,
           "correctness_auroc_test": {a: roc_auc_score(d["test"]["correct"][a], p_hat["test"][a]) for a in MENU},
           "oracle_accuracy_menu_test": 100 * np.max([d["test"]["correct"][a] for a in MENU], 0).mean()}

    # the gate, on dev
    dev = d["dev"]
    r_dev = rewards(dev, PRIMARY)
    best_fixed = max(MENU, key=lambda a: r_dev[a].mean())
    menu_r, _ = policy(dev, p_hat["dev"], mean_cost, MENU, PRIMARY)
    g1 = boot(menu_r - r_dev[best_fixed])
    g2 = max(rescue_auc[a]["dev"] for a in NEW)
    out["gate"] = {"best_fixed_action_dev": best_fixed, "menu_minus_best_fixed_dev": g1,
                   "best_new_partner_rescue_auroc_dev": g2,
                   "go": bool(g1["mean"] >= 2.0 and g1["lo"] > 0 and g2 >= 0.72)}

    # descriptive, on test: each pairing of self with one partner, and the full menu
    test, rows = d["test"], []
    for lam in LAMBDAS:
        r = rewards(test, lam)
        for name, actions in [(f"self+{a}", ("self", a)) for a in MENU[1:]] + [("full menu", MENU)]:
            pr, pick = policy(test, p_hat["test"], mean_cost, actions, lam)
            oracle = np.max([r[a] for a in actions], 0)
            row = {"pairing": name, "lambda": lam, "policy_reward": pr.mean(),
                   "gain_vs_never_x100": 100 * (pr - r["self"]).mean(),
                   "oracle_gain_x100": 100 * (oracle - r["self"]).mean(),
                   "share_of_oracle": (pr - r["self"]).mean() / (oracle - r["self"]).mean(),
                   "handoff_rate": float((pick != "self").mean()),
                   "policy_accuracy": 100 * np.choose([actions.index(p) for p in pick],
                                                      [test["correct"][a] for a in actions]).mean(),
                   "policy_mean_cost": np.choose([actions.index(p) for p in pick],
                                                 [test["cost"][a] for a in actions]).mean()}
            if len(actions) == 2:
                a = actions[1]
                mix_acc, _ = blind_mix(test, a, row["policy_mean_cost"])
                row.update({"phi_with_self": phi(test["correct"]["self"], test["correct"][a]),
                            "only_partner_share": 100 * ((test["correct"]["self"] == 0) & (test["correct"][a] == 1)).mean(),
                            "accuracy_minus_blind_mix_equal_cost": row["policy_accuracy"] - 100 * mix_acc})
            rows.append(row)
    pairings = pd.DataFrame(rows)
    pairings.to_csv(RESULTS / "full" / "partners_pairings.csv", index=False)

    r = rewards(test, PRIMARY)
    best_fixed_test = max(MENU, key=lambda a: r[a].mean())
    menu_test, _ = policy(test, p_hat["test"], mean_cost, MENU, PRIMARY)
    out["test_menu_minus_best_fixed"] = {"best_fixed": best_fixed_test, **boot(menu_test - r[best_fixed_test])}
    out["test_menu_minus_never"] = boot(menu_test - r["self"])

    subj = pd.DataFrame({"subject": test["subject"],
                         **{a: test["correct"][a] for a in MENU},
                         **{f"rescue_{a}": (test["correct"]["self"] == 0) & (test["correct"][a] == 1) for a in MENU[1:]}})
    subjects = (100 * subj.groupby("subject").mean()).round(1)
    subjects["n"] = subj.groupby("subject").size()
    subjects.to_csv(RESULTS / "full" / "partners_subjects.csv")

    text = json.dumps(out, indent=2, default=float)
    (RESULTS / "full" / "partners_tests.json").write_text(text)
    print(text)
    print("\n" + pairings[pairings["lambda"] == PRIMARY].round(3).to_string(index=False))
    print("\n" + subjects.to_string())


if __name__ == "__main__":
    main()
