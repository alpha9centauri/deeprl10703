"""E1 end to end: score, build the environments, fit on train, select on dev, test once.

    .venv/bin/python e1/run.py --tag full

Follows prereg/PREREG_E1.md. Every hyperparameter is chosen on dev at the primary
lambda and then held fixed across the grid. Test is touched only in the final block.
Writes e1_summary.csv, e1_seeds.csv, e1_tests.json and e1_actuals.json under
results/<tag>/, so a dry run can never be mistaken for the real one.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import DATA, RESULTS, read_jsonl, score_one, write_jsonl
from env import NEVER, build
import policies as P

LAMBDAS = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
PRIMARY = 0.3
BUDGETS = (1000, 1400, 1800)
SEEDS = range(5)
B, BOOT_SEED = 10_000, 20261201


def _score(row):
    ok, note = score_one(row["gold"], row["output"])
    return {**row, "correct": ok, "score_note": note}


def scored(tag, model, split):
    out = DATA / tag / f"scored_{model}_{split}.jsonl"
    if not out.exists():
        rows = read_jsonl(DATA / tag / f"{model}_{split}.jsonl")
        with ProcessPoolExecutor() as pool:
            write_jsonl(out, list(pool.map(_score, rows, chunksize=64)))
    return read_jsonl(out)


def embeddings(tag, split, ids):
    arr = np.load(DATA / tag / f"embed_{split}.npy")
    order = {i: k for k, i in enumerate(json.loads((DATA / tag / f"embed_{split}.ids.json").read_text()))}
    return arr[[order[i] for i in ids]]


def boot(delta, rng_seed=BOOT_SEED):
    """Mean of a paired per-question difference, its 95% interval, and a two-sided p."""
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(delta), (B, len(delta)))
    means = delta[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return float(delta.mean()), float(lo), float(hi), float(p)


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--iters", type=int, default=3000)
    args = ap.parse_args()
    out = RESULTS / args.tag
    out.mkdir(parents=True, exist_ok=True)

    rows = {s: (scored(args.tag, "small", s), scored(args.tag, "large", s))
            for s in ("train", "dev", "test")}
    c_big = 5.0 * np.mean([r["gen_tokens"] for r in rows["train"][1]])
    env = {s: build(*rows[s], c_big=c_big) for s in rows}
    emb = {s: embeddings(args.tag, s, env[s].ids) for s in env}
    print(f"C_big = {c_big:.1f};  n = " + ", ".join(f"{s} {env[s].n}" for s in env))

    qm = P.QuestionModel().fit(emb["train"], env["train"])
    prior = {"train": qm.train_prior, "dev": qm.prior(emb["dev"]), "test": qm.prior(emb["test"])}
    feats = {s: qm.features(emb[s]) for s in env}
    means = P.length_means(env["train"])
    scaler = P.TrajScaler().fit(env["train"])

    # ------------------------------------------------ choose hyperparameters on dev
    dev, lam = env["dev"], PRIMARY
    rl_grid = list(product((0.02, 0.05, 0.1), (1e-3, 1e-2)))

    def dev_mean(train_fn, apply_fn):
        return np.mean([dev.summary(apply_fn(train_fn(seed)), lam)["reward"] for seed in SEEDS])

    a2_hp = max(rl_grid, key=lambda hp: dev_mean(
        lambda seed: P.train_start_reinforce(feats["train"], env["train"], lam, seed,
                                             lr=hp[0], l2=hp[1], iters=args.iters)[0],
        lambda w: P.start_policy(w, feats["dev"])))
    s4_hp = max(rl_grid, key=lambda hp: dev_mean(
        lambda seed: P.train_stop_reinforce(env["train"], prior["train"], scaler, lam, seed,
                                            lr=hp[0], l2=hp[1], iters=args.iters),
        lambda w: P.stop_policy(w, dev, prior["dev"], scaler)))
    s3_hp = max(product((0.1, 1.0, 10.0), (1, 2)), key=lambda hp: dev.summary(
        P.S3LongstaffSchwartz(alpha=hp[0], degree=hp[1]).fit(
            env["train"], prior["train"], scaler, lam)(dev, prior["dev"]), lam)["reward"])
    print(f"selected on dev: A2 {a2_hp}, S4 {s4_hp}, S3 (alpha, degree) {s3_hp}")

    s2 = P.S2Myopic().fit(env["train"], prior["train"], scaler)

    # ------------------------------------------------ every policy at every lambda
    summary, seed_rows, per_q = [], [], {}

    def record(name, split, lam_, stop, seed=None):
        s = env[split].summary(stop, lam_)
        rate = s["handoff_rate"]
        rand_acc, _ = env[split].random_same_rate(rate)
        row = {"policy": name, "split": split, "lambda": lam_, "seed": seed, **s,
               "excess_over_same_rate_random": s["accuracy"] - rand_acc}
        (seed_rows if seed is not None else summary).append(row)
        if split == "test" and lam_ == PRIMARY:
            per_q.setdefault(name, []).append(env[split].outcome(stop, lam_)[2])

    for lam_ in LAMBDAS:
        tau = P.fit_s1_tau(env["train"], prior["train"], lam_, means)
        s3 = P.S3LongstaffSchwartz(alpha=s3_hp[0], degree=s3_hp[1]).fit(
            env["train"], prior["train"], scaler, lam_)
        a2_w = [P.train_start_reinforce(feats["train"], env["train"], lam_, seed,
                                        lr=a2_hp[0], l2=a2_hp[1], iters=args.iters)[0]
                for seed in SEEDS]
        s4_w = [P.train_stop_reinforce(env["train"], prior["train"], scaler, lam_, seed,
                                       lr=s4_hp[0], l2=s4_hp[1], iters=args.iters)
                for seed in SEEDS]
        for split in ("dev", "test"):
            e, pr = env[split], prior[split]
            record("1.5B alone", split, lam_, np.full(e.n, NEVER))
            record("7B alone", split, lam_, np.zeros(e.n, int))
            oracle = np.where(e.handoff_payoff(lam_)[:, 0] > e.answer_payoff(lam_), 0, NEVER)
            record("oracle", split, lam_, oracle)
            record("A1", split, lam_, P.a1_plugin(pr, lam_, c_big, means))
            record("S1", split, lam_, P.s1_threshold(e, pr, lam_, means, tau))
            record("S2", split, lam_, s2(e, pr, lam_, means))
            record("S3", split, lam_, s3(e, pr))
            for seed in SEEDS:
                record("A2", split, lam_, P.start_policy(a2_w[seed], feats[split]), seed)
                record("S4", split, lam_, P.stop_policy(s4_w[seed], e, pr, scaler), seed)

    for budget in BUDGETS:
        for seed in SEEDS:
            w, lam_end = P.train_start_reinforce(feats["train"], env["train"], PRIMARY, seed,
                                                 lr=a2_hp[0], l2=a2_hp[1], iters=args.iters,
                                                 budget=budget)
            for split in ("dev", "test"):
                s = env[split].summary(P.start_policy(w, feats[split]), PRIMARY)
                seed_rows.append({"policy": f"A3 budget {budget}", "split": split,
                                  "lambda": lam_end, "seed": seed, **s,
                                  "budget": budget,
                                  "budget_rel_error": (s["mean_cost"] - budget) / budget})

    summary, seeds = pd.DataFrame(summary), pd.DataFrame(seed_rows)
    summary.to_csv(out / "e1_summary.csv", index=False)
    seeds.to_csv(out / "e1_seeds.csv", index=False)

    # ------------------------------------------------ the preregistered tests, on test
    def dev_reward(name):
        rows_ = (seeds if name in ("A2", "S4") else summary)
        return rows_[(rows_.policy == name) & (rows_.split == "dev")
                     & (rows_["lambda"] == PRIMARY)]["reward"].mean()

    def test_vector(name):
        return np.mean(per_q[name], axis=0)          # seed-averaged for A2 and S4

    best_start = max(("A1", "A2"), key=dev_reward)
    best_stop = max(("S2", "S3", "S4"), key=dev_reward)
    best_learned = max(("S3", "S4"), key=dev_reward)

    a2 = seeds[(seeds.policy == "A2") & (seeds.split == "test")]
    rhos = [spearmanr(g["lambda"], g["handoff_rate"]).statistic for _, g in a2.groupby("seed")]
    pooled = spearmanr(a2["lambda"], a2["handoff_rate"])
    h2 = boot(test_vector(best_stop) - test_vector(best_start))
    h3 = boot(test_vector(best_learned) - test_vector("S1"))
    adj = holm([pooled.pvalue, h2[3], h3[3]])
    tests = {
        "H1": {"per_seed_spearman": rhos, "pooled_spearman": pooled.statistic,
               "p": pooled.pvalue, "p_holm": adj[0],
               "holds": bool(all(r < 0 for r in rhos))},
        "H2": {"best_stop": best_stop, "best_start": best_start, "diff_x100": 100 * h2[0],
               "ci_x100": [100 * h2[1], 100 * h2[2]], "p": h2[3], "p_holm": adj[1]},
        "H3": {"learned": best_learned, "diff_x100": 100 * h3[0],
               "ci_x100": [100 * h3[1], 100 * h3[2]], "p": h3[3], "p_holm": adj[2]},
        "A2_minus_A1_x100": 100 * boot(test_vector("A2") - test_vector("A1"))[0],
    }
    (out / "e1_tests.json").write_text(json.dumps(tests, indent=2, default=float))

    t = summary[(summary.split == "test") & (summary["lambda"] == PRIMARY)].set_index("policy")
    st = seeds[(seeds.split == "test") & (seeds["lambda"] == PRIMARY)].groupby("policy").mean(numeric_only=True)
    best_stop_row = st.loc[best_stop] if best_stop == "S4" else t.loc[best_stop]
    a3 = seeds[(seeds.split == "test") & seeds.policy.str.startswith("A3")]
    actuals = {
        "acc_small_test": t.loc["1.5B alone", "accuracy"],
        "acc_large_test": t.loc["7B alone", "accuracy"],
        "c_big": c_big,
        "h1_all_seeds_monotone": tests["H1"]["holds"],
        "h1_min_seed_spearman": max(rhos),
        "a1_handoff_rate_test_lam0.3": t.loc["A1", "handoff_rate"],
        "a1_excess_over_random_test_lam0.3": t.loc["A1", "excess_over_same_rate_random"],
        "a2_minus_a1_reward_x100_test_lam0.3": tests["A2_minus_A1_x100"],
        "a3_budget_error_test_max_rel": float(a3["budget_rel_error"].abs().max()),
        "h2_best_stop_minus_best_start_reward_x100_test_lam0.3": tests["H2"]["diff_x100"],
        "h2_interval_excludes_zero": tests["H2"]["ci_x100"][0] > 0 or tests["H2"]["ci_x100"][1] < 0,
        "stop_share_handoffs_after_t0": best_stop_row["late_share"],
        "stop_median_t_of_late_handoffs": best_stop_row["median_late_t"],
        "h3_learned_minus_threshold_reward_x100_test_lam0.3": tests["H3"]["diff_x100"],
        "h3_interval_excludes_zero": tests["H3"]["ci_x100"][0] > 0 or tests["H3"]["ci_x100"][1] < 0,
    }
    (out / "e1_actuals.json").write_text(json.dumps(actuals, indent=2, default=float))

    print(f"\n=== test, lambda = {PRIMARY} ===")
    cols = ["accuracy", "mean_cost", "reward", "handoff_rate", "late_share",
            "excess_over_same_rate_random"]
    print(pd.concat([t[cols], st[cols]]).round(3).to_string())
    print(json.dumps(tests, indent=2, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
