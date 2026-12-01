"""E1 exploratory analysis: questions the preregistered tests did not ask.

    .venv/bin/python e1/explore.py --tag full

Everything here was decided after seeing the preregistered results and is reported as
exploratory, never as a test. It refits only the deterministic policies (A1 and S3, with
the hyperparameters run.py selected on dev), checks they reproduce run.py's numbers,
then asks:

  - Does S3 beat the 1.5B alone and A1 on test reward at the primary lambda?
  - Along the whole frontier, how much accuracy does S3 add over A1 at equal cost?
  - How does S3's behaviour change with MATH difficulty level?
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import RESULTS
from env import NEVER, build
import policies as P
from run import LAMBDAS, PRIMARY, boot, embeddings, scored

S3_HP = (0.1, 2)      # alpha, degree: what run.py selected on dev for the full data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    out = RESULTS / args.tag

    rows = {s: (scored(args.tag, "small", s), scored(args.tag, "large", s))
            for s in ("train", "dev", "test")}
    c_big = 5.0 * np.mean([r["gen_tokens"] for r in rows["train"][1]])
    env = {s: build(*rows[s], c_big=c_big) for s in rows}
    emb = {s: embeddings(args.tag, s, env[s].ids) for s in env}
    qm = P.QuestionModel().fit(emb["train"], env["train"])
    prior = {"train": qm.train_prior, "test": qm.prior(emb["test"])}
    means, scaler = P.length_means(env["train"]), P.TrajScaler().fit(env["train"])
    test = env["test"]

    stops, points = {}, []
    for lam in LAMBDAS:
        s3 = P.S3LongstaffSchwartz(*S3_HP).fit(env["train"], prior["train"], scaler, lam)
        stops[("S3", lam)] = s3(test, prior["test"])
        stops[("A1", lam)] = P.a1_plugin(prior["test"], lam, c_big, means)
        for name in ("A1", "S3"):
            s = test.summary(stops[(name, lam)], lam)
            points.append({"policy": name, "lambda": lam, **s})
    points = pd.DataFrame(points)

    # the refit must reproduce run.py, or nothing below describes the reported policies
    reported = pd.read_csv(out / "e1_summary.csv")
    reported = reported[(reported.split == "test")].set_index(["policy", "lambda"])
    for p in points.itertuples():
        want = reported.loc[(p.policy, p._2), "reward"]
        assert abs(want - p.reward) < 1e-9, f"{p.policy} at {p._2}: refit {p.reward} vs {want}"

    lam = PRIMARY
    reward = lambda stop: test.outcome(stop, lam)[2]
    small_only = reward(np.full(test.n, NEVER))
    s3, a1 = reward(stops[("S3", lam)]), reward(stops[("A1", lam)])
    pairs = {name: dict(zip(("diff_x100", "lo_x100", "hi_x100", "p"),
                            [100 * v if i < 3 else v for i, v in enumerate(boot(d))]))
             for name, d in (("S3_minus_small_alone", s3 - small_only),
                             ("A1_minus_small_alone", a1 - small_only),
                             ("S3_minus_A1", s3 - a1))}

    # equal cost: interpolate A1's frontier at each S3 point's cost
    a1_curve = points[points.policy == "A1"].sort_values("mean_cost")
    equal_cost = []
    for p in points[points.policy == "S3"].itertuples():
        a1_acc = float(np.interp(p.mean_cost, a1_curve.mean_cost, a1_curve.accuracy))
        rand_acc = float(np.interp(p.mean_cost,
                                   [test.small_tokens.mean(), 5 * test.large_tokens.mean()],
                                   [100 * test.small_correct.mean(),
                                    100 * test.large_correct.mean()]))
        equal_cost.append({"lambda": p._2, "cost": round(p.mean_cost, 1),
                           "S3_accuracy": round(p.accuracy, 2),
                           "A1_at_same_cost": round(a1_acc, 2),
                           "S3_minus_A1": round(p.accuracy - a1_acc, 2),
                           "S3_minus_random": round(p.accuracy - rand_acc, 2),
                           "late_share": round(p.late_share, 3)})

    by_level = []
    stop = stops[("S3", lam)]
    correct = test.outcome(stop, lam)[0]
    for level in sorted(set(test.level)):
        m = test.level == level
        handed = stop[m] != NEVER
        by_level.append({"level": int(level), "n": int(m.sum()),
                         "small_acc": round(100 * test.small_correct[m].mean(), 1),
                         "large_acc": round(100 * test.large_correct[m].mean(), 1),
                         "S3_acc": round(100 * correct[m].mean(), 1),
                         "S3_handoff_rate": round(handed.mean(), 3),
                         "S3_late_share": round(float((stop[m][handed] > 0).mean()), 3)
                         if handed.any() else None})

    result = {"note": "exploratory: chosen after the preregistered results were seen",
              "lambda": lam, "paired_test_reward": pairs,
              "equal_cost_frontier": equal_cost, "S3_by_level": by_level}
    (out / "e1_exploratory.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(pairs, indent=2, default=lambda x: round(float(x), 4)))
    print("\n" + pd.DataFrame(equal_cost).to_string(index=False))
    print("\n" + pd.DataFrame(by_level).to_string(index=False))


if __name__ == "__main__":
    main()
