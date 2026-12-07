"""Measure the training objective and attribute frozen early and late decisions."""
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from data import CBIG, HERE, LAMBDA, PREFIX, load, save
from environment import outcomes
from operating import bracket, frontier

RESULT = HERE / "results"
SEEDS = range(6101, 6106)


def raw_policy(values, scores, reference, arm):
    ys, yb, ts, tb = values.astype(float).T
    logits = np.asarray(scores, dtype=float)
    ref = np.asarray(reference, dtype=float)
    p, q = expit(logits).T
    kl = expit(logits) * (logits - ref) + np.logaddexp(0, ref) - np.logaddexp(0, logits)
    if arm == "gateway":
        q = np.zeros_like(q)
    penalty = kl[:, 0]
    if arm == "combined":
        penalty = penalty + (1 - p) * (ts > PREFIX) * kl[:, 1]
    correct, cost, late = outcomes(p, q, ts > PREFIX, ys, yb, ts, tb)
    reward = correct - LAMBDA * cost / CBIG
    return dict(accuracy=correct.mean(), cost=cost.mean(), early=p.mean(), late=late.mean(),
                reward=reward.mean(), objective=(reward - 0.02 * penalty).mean())


def labels(values):
    ys, yb, ts, tb = values.astype(float).T
    gain = yb - ys
    cost = 5 * tb - ts
    return dict(n=len(gain), rescue=int((gain > 0).sum()), harm=int((gain < 0).sum()),
                tie=int((gain == 0).sum()), more_expensive_tie=int(((gain == 0) & (cost > 0)).sum()),
                favorable_reward=int((gain > LAMBDA * cost / CBIG).sum()))


def training_summary():
    with np.load(RESULT / "audit-training-scores.npz") as source:
        train = dict(source)
    with np.load(RESULT / "worker-development.npz") as source:
        dev = dict(source)
    with np.load(RESULT / "budget-development.npz") as source:
        np.testing.assert_array_equal(dev["ids"], source["ids"])
        dev_values = source["outcomes"]
    math = train["dataset"] == "math"
    per_seed = {}
    for seed in SEEDS:
        draws = train[f"draws_{seed}"]
        used = np.zeros(len(math), dtype=bool)
        used[draws] = True
        splits = dict(all_draws=draws, math_draws=draws[math[draws]],
                      unvisited_math=np.flatnonzero(math & ~used))
        per_seed[seed] = {}
        for split, index in splits.items():
            rows = dict(n=len(index), distinct=len(np.unique(index)))
            for arm in ("gateway", "combined"):
                prior = train["prior"][index]
                values = train["outcomes"][index]
                rows[arm] = dict(before=raw_policy(values, prior, prior, arm),
                                 after=raw_policy(values, train[f"{arm}_{seed}"][index], prior, arm))
            warm = np.column_stack([train[f"warm_{seed}"][index], np.zeros(len(index))])
            plain = np.column_stack([train[f"plain_{seed}"][index], np.zeros(len(index))])
            rows["original_gateway"] = dict(before=raw_policy(values, warm, warm, "gateway"),
                                            after=raw_policy(values, plain, warm, "gateway"))
            per_seed[seed][split] = rows
        prior = dev["prior_gateway_6101"]
        per_seed[seed]["development"] = {
            arm: dict(before=raw_policy(dev_values, prior, prior, arm),
                      after=raw_policy(dev_values, dev[f"{arm}_{seed}"], prior, arm))
            for arm in ("gateway", "combined")}
    return dict(pool=labels(train["outcomes"]), math_pool=labels(train["outcomes"][math]),
                per_seed=per_seed)


def ranked_at_spend(score, available, unit_cost, spend):
    """Rank reachable cases and mix equal-score ties at the aggregate late spend."""
    prob = np.zeros(len(score))
    if spend == 0:
        return prob
    _, group = np.unique(-score[available], return_inverse=True)
    incremental = np.bincount(group, weights=unit_cost[available])
    cumulative = np.r_[0.0, np.cumsum(incremental)]
    j, alpha = bracket(cumulative, spend)
    prob[available] = (group < j) + alpha * (group == j)
    np.testing.assert_allclose(prob @ unit_cost, spend, rtol=0, atol=1e-5)
    return prob


def route_summary(scores, cfg, values, budget, question_only=None):
    cut = np.asarray(cfg["thresholds"])
    curve = frontier(scores, values, cut, details=True)
    j, alpha = bracket(curve["cost"].mean(0), budget)
    def mix(key):
        return (1 - alpha) * curve[key][:, j] + alpha * curve[key][:, j + 1]
    ys, yb, ts, tb = values.T
    rescue, harm = (1 - ys) * yb, ys * (1 - yb)
    p, late = mix("early"), mix("late")
    late_cost = 5 * tb + PREFIX - ts
    row = dict(accuracy=mix("accuracy").mean(), cost=mix("cost").mean(), early=p.mean(),
               late=late.mean(), late_over_reached=late.sum() / mix("eligible_after_entry").sum(),
               early_rescue=(p * rescue).mean(), early_harm=(p * harm).mean(),
               late_rescue=(late * rescue).mean(), late_harm=(late * harm).mean(),
               incremental_late_cost=(late * late_cost).mean(), restart_overhead=PREFIX * late.mean())
    np.testing.assert_allclose(row["cost"], budget, atol=1e-6)
    np.testing.assert_allclose(row["accuracy"], (ys + (p + late) * (yb - ys)).mean(), atol=1e-9)
    if question_only is not None:
        no_prefix = np.zeros(len(ys))
        blind = np.zeros(len(ys))
        for index, weight in ((j, 1 - alpha), (j + 1, alpha)):
            risk = (curve["early"][:, index] == 0) & (ts > PREFIX)
            spend = curve["late"][:, index] @ late_cost
            no_prefix += weight * ranked_at_spend(question_only, risk, late_cost, spend)
            if spend:
                rate = spend / late_cost[risk].sum()
                if not 0 <= rate <= 1:
                    raise ValueError("Blind checkpoint probabilities cannot match spend")
                blind += weight * rate * risk
        for name, prob in (("prior_ranked", no_prefix), ("blind_reachable", blind)):
            np.testing.assert_allclose(prob @ late_cost, late @ late_cost, atol=1e-5)
            row[name + "_late_net"] = (prob * (yb - ys)).mean()
    return row


def frozen_routes(followup):
    stem = "worker-" if followup else ""
    freeze = load(RESULT / f"{stem}freeze.json")
    published = load(RESULT / f"{stem}estimates.json")
    with np.load(RESULT / f"{stem}predictions.npz") as source:
        data = dict(source)
    values = data["outcomes"].astype(float)
    eligible = values[:, 2] > PREFIX
    budget = published["target"]
    modes = ["gateway", "combined"]
    if followup:
        modes += ["prior_gateway", "prior_combined"]
    rows = {}
    for arm in modes:
        configs = freeze["arms"][arm] if followup else freeze["arms"][arm]["configs"]
        scores = data["prior"][None] if arm.startswith("prior_") else data[arm]
        per_seed = []
        for logits, config in zip(scores, configs, strict=True):
            prior = data["prior"][:, 0] if followup else None
            row = route_summary(logits, config, values, budget, prior if arm == "combined" else None)
            if followup and arm == "gateway":
                row["entry_rank_vs_prior"] = spearmanr(logits[:, 0], prior).statistic
                row["mean_logit_change"] = (logits[:, 0] - prior).mean(dtype=float)
            if arm.endswith("combined"):
                row["entry_vs_late_spearman"] = spearmanr(logits[eligible, 0], logits[eligible, 1]).statistic
            per_seed.append(row)
        mean = {key: float(np.mean([r[key] for r in per_seed])) for key in per_seed[0]}
        np.testing.assert_allclose(mean["accuracy"], published["systems"][arm]["matched"]["accuracy"], atol=1e-9)
        rows[arm] = dict(mean=mean, per_seed=per_seed)
    return dict(n=len(values), budget=budget, arms=rows)


if __name__ == "__main__":
    save(RESULT / "training-audit.json",
         dict(training=training_summary(), original=frozen_routes(False), followup=frozen_routes(True)))
