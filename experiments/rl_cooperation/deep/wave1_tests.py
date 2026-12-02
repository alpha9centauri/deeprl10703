"""Wave 1's preregistered tests on test, from deep_checkpoints.csv (prereg/PREREG_DEEP.md).

    .venv/bin/python deep/wave1_tests.py

Each run was evaluated on test once, at its dev-selected checkpoint (E6a: ckpt-100).
The run is the unit: across-seed means with t-intervals. H4 also gets a paired bootstrap
over questions on seed-averaged reward, so its six test files are rescored per question.
Writes results/full/wave1_tests.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import DATA, RESULTS, read_jsonl, split_path
from score_eval import C_BIG, score_file

B, BOOT_SEED = 10_000, 20261202
LEVELS = (1, 2, 3, 4, 5)


def arm(run):
    return re.sub(r"-s\d$", "", run)


def seeds_ci(x):
    x = np.asarray(x, float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": x.mean(), "lo": x.mean() - half, "hi": x.mean() + half, "runs": x.round(4).tolist()}


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d, se = a.mean() - b.mean(), np.sqrt(va + vb)
    if se == 0:
        return {"diff": d, "lo": d, "hi": d, "p": 1.0 if d == 0 else 0.0}
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(0.975, df) * se
    return {"diff": d, "lo": d - half, "hi": d + half, "p": float(2 * stats.t.sf(abs(d / se), df))}


def holm(ps):
    order, adj, running = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def per_question_reward(run, ckpt, lam, gold, level, large):
    f = DATA / "deep" / "evals" / run / "test" / f"{ckpt}.jsonl"
    df = score_file(f, "test", gold, level, large).sort_values("id")
    return (df.correct - lam * df.cost / C_BIG).to_numpy()


def main():
    t = pd.read_csv(RESULTS / "full" / "deep_checkpoints.csv")
    t["arm"] = t.run.map(arm)
    test = t[(t.split == "test") & ~t.blocked].set_index("run")
    test_b = t[(t.split == "test") & t.blocked].set_index("run")
    dev = t[(t.split == "dev") & ~t.blocked]
    dev_b = t[(t.split == "dev") & t.blocked]
    sel = test.checkpoint.to_dict()
    at_sel = lambda d: d[[sel.get(r) == c for r, c in zip(d.run, d.checkpoint)]]
    e1 = pd.read_csv(RESULTS / "full" / "e1_summary.csv")
    e1 = e1[e1.split == "test"].set_index(["policy", "lambda"]).reward
    out = {}

    e2 = {}
    for a in sorted(test.arm.unique()):
        if not a.startswith("e2"):
            continue
        lam = float(re.search(r"-l([\d.]+)", a).group(1))
        runs = test[test.arm == a]
        reward = seeds_ci(runs[f"reward_{lam}"])
        e2[a] = {"lambda": lam, "test_handoff_rate": seeds_ci(runs.handoff_rate),
                 "test_reward": reward, "test_accuracy": seeds_ci(runs.accuracy),
                 "regret_vs_A1_x100": 100 * (e1["A1", lam] - reward["mean"]),
                 "regret_vs_oracle_x100": 100 * (e1["oracle", lam] - reward["mean"]),
                 "minus_never_x100": 100 * (reward["mean"] - e1["1.5B alone", lam])}
    out["E2"] = e2

    dev_r = at_sel(dev).groupby("arm")["reward_0.3"].mean()
    v = "v2" if dev_r["e4a-v2"] >= dev_r["e4a-v3"] else "v3"
    qs = {r["id"]: r for r in read_jsonl(split_path("math", "test"))}
    gold = {i: r["gold"] for i, r in qs.items()}
    level = {i: int(str(r.get("level") or "Level 0").split()[-1]) for i, r in qs.items()}
    large = {r["id"]: r for r in read_jsonl(DATA / "full" / "scored_large_test.jsonl")}
    per_q = {r: per_question_reward(r, sel[r], 0.3, gold, level, large)
             for r in test.index if arm(r) in (f"e4a-{v}", f"e2-{v}-l0.3")}
    e4a = np.mean([per_q[r] for r in per_q if arm(r) == f"e4a-{v}"], 0)
    e2s = np.mean([per_q[r] for r in per_q if arm(r) == f"e2-{v}-l0.3"], 0)
    rng = np.random.default_rng(BOOT_SEED)
    d = e4a - e2s
    means = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    out["H4"] = {"variant_chosen_on_dev": v,
                 "across_seeds_x100": {k: 100 * x if k != "p" else x for k, x in
                                       welch(test.loc[test.arm == f"e4a-{v}", "reward_0.3"],
                                             test.loc[test.arm == f"e2-{v}-l0.3", "reward_0.3"]).items()},
                 "paired_bootstrap_x100": {"mean": 100 * d.mean(), "lo": 100 * lo, "hi": 100 * hi,
                                           "p": float(min(1, 2 * min((means <= 0).mean(), (means >= 0).mean())))},
                 "test_handoff_rate": {a: seeds_ci(test.loc[test.arm == a, "handoff_rate"])["mean"]
                                       for a in ("e4a-v2", "e4a-v3")},
                 "test_mid_solution_share": {a: test.loc[test.arm == a, "mid_solution_share"].round(3).tolist()
                                             for a in ("e4a-v2", "e4a-v3")}}

    dev_solo = at_sel(dev_b).groupby("arm").accuracy.mean()
    joint = "e2-v2-l0.3" if dev_solo["e2-v2-l0.3"] >= dev_solo["e2-v3-l0.3"] else "e2-v3-l0.3"
    tests = {L: welch(test_b.loc[test_b.arm == joint, f"acc_level_{L}"],
                      test_b.loc[test_b.arm == "e5-solver", f"acc_level_{L}"]) for L in LEVELS}
    adj = holm([tests[L]["p"] for L in LEVELS])
    out["E5"] = {"joint_chosen_on_dev": joint,
                 "solo_accuracy": {a: seeds_ci(test_b.loc[test_b.arm == a, "accuracy"]) for a in (joint, "e5-solver")},
                 "base_1.5B_test_accuracy": 100 * np.mean([r["correct"] for r in
                                                           read_jsonl(DATA / "full" / "scored_small_test.jsonl")]),
                 **{f"H5.L{L}": {**tests[L], "p_holm": float(adj[k])} for k, L in enumerate(LEVELS)}}

    e6 = {}
    for b in (1000, 1800):
        for s in (0, 1, 2):
            r = f"e6a-b{b}-s{s}"
            final_lam = json.loads((DATA / "deep" / "wave1" / r / "train_summary.json").read_text())["final_lam"]
            cost = test.loc[r, "mean_cost"]
            e6[r] = {"target": b, "test_mean_cost": cost, "relative_error": (cost - b) / b,
                     "within_15pct": abs(cost - b) / b <= 0.15, "final_lambda": final_lam,
                     "test_handoff_rate": test.loc[r, "handoff_rate"], "test_reward_0.3": test.loc[r, "reward_0.3"]}
    out["H6"] = {"runs": e6, "within": int(sum(x["within_15pct"] for x in e6.values())),
                 "holds": sum(x["within_15pct"] for x in e6.values()) >= 5}

    text = json.dumps(out, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    (RESULTS / "full" / "wave1_tests.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
