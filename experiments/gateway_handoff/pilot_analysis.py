"""Compare the pilot policies on held-out development folds at equal output cost."""
import numpy as np
from scipy.special import expit

from data import PREFIX, save
from environment import outcomes
from operating import FRACTION, RATES, at_budget, bracket, cuts, frontier, interpolate, thresholds
from training_audit import RESULT, SEEDS

ARMS = ("prior", "fixed_price", "budget", "marginal_checkpoint", "conditional_checkpoint")
PAIRS = (("budget", "fixed_price"), ("budget", "prior"), ("fixed_price", "prior"),
         ("conditional_checkpoint", "marginal_checkpoint"), ("conditional_checkpoint", "fixed_price"),
         ("marginal_checkpoint", "fixed_price"))


def fold_curve(logits, values, folds, arm):
    is_combined = arm.endswith("checkpoint")
    grid = {}
    for train, validation in (folds, folds[::-1]):
        z = logits[train]
        cut = thresholds(z, values[train], "combined" if is_combined else "gateway")
        if arm == "conditional_checkpoint":
            rates = 1 - (1 - RATES) ** 0.5
            eligible = values[train, 2] > PREFIX
            for i, rate in enumerate(rates):
                reached = eligible & (z[:, 0] <= cut[0, i])
                cut[1, i] = cuts(z[reached, 1], [rate])[0] if reached.any() else 1e6
        trace = frontier(logits[validation], values[validation], cut, details=True)
        for key in ("accuracy", "cost", "early", "late"):
            if key not in grid:
                grid[key] = np.empty((len(values), len(RATES)), dtype=np.float32)
            grid[key][validation] = trace[key]
    return grid


def compare(curves, big_cost, pairs, bootstrap_seed):
    arms = list(curves)
    budget = FRACTION * big_cost.mean()
    systems = {}
    for arm, series in curves.items():
        points = []
        for trace in series:
            means = {k: v.mean(0, dtype=float) for k, v in trace.items()}
            low, alpha = bracket(means["cost"], budget)
            points.append({k: float(interpolate(v, low, alpha)) for k, v in means.items()})
        matched = {k: float(np.mean([p[k] for p in points])) for k in points[0]}
        np.testing.assert_allclose(matched["cost"], budget, atol=1e-7)
        systems[arm] = dict(matched=matched, per_seed=points)
    # Columns hold each seed's accuracy and cost across the frozen threshold grid.
    blocks = [np.stack([np.stack([grid[k] for k in ("accuracy", "cost")]) for grid in curves[arm]])
              for arm in arms]
    data = np.stack(blocks)
    n = len(big_cost)
    matrix = np.ascontiguousarray(data.transpose(3, 0, 1, 2, 4).reshape(n, -1), dtype=np.float32)
    rng = np.random.default_rng(bootstrap_seed)
    samples = []
    for start in range(0, 5000, 64):
        size = min(64, 5000 - start)
        counts = rng.multinomial(n, np.full(n, 1 / n), size).astype(np.float32)
        weights = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), size) / len(SEEDS)
        means = (counts @ matrix).reshape(size, len(arms), len(SEEDS), 2, len(RATES)).astype(float) / n
        budgets = FRACTION * (counts @ big_cost / n)
        matched = at_budget(means[:, :, :, 0, :], means[:, :, :, 1, :], budgets[:, None, None])
        samples.append((matched * weights[:, None, :]).sum(axis=2))
    samples = np.concatenate(samples)
    comparisons = []
    for first, second in pairs:
        differences = samples[:, arms.index(first)] - samples[:, arms.index(second)]
        point = systems[first]["matched"]["accuracy"] - systems[second]["matched"]["accuracy"]
        comparisons.append(dict(first=first, second=second, difference=point,
                                ci95=np.percentile(differences, [2.5, 97.5]).tolist()))
    return systems, comparisons


def main():
    with np.load(RESULT / "budget-development.npz") as src:
        pilot = dict(src)
    with np.load(RESULT / "worker-development.npz") as src:
        previous = dict(src)
    np.testing.assert_array_equal(previous["ids"], pilot["ids"])
    values = pilot["outcomes"].astype(float)
    ys, yb, ts, tb = values.T
    budget = FRACTION * 5 * tb.mean()
    folds = np.array_split(np.random.default_rng(73114).permutation(len(values)), 2)
    curves = {arm: [] for arm in ARMS}
    raw = {arm: [] for arm in ARMS[:3]}
    for seed in SEEDS:
        scores = dict(prior=previous["prior_gateway_6101"], fixed_price=previous[f"gateway_{seed}"],
                      budget=pilot[f"budget_{seed}"], marginal_checkpoint=previous[f"combined_{seed}"],
                      conditional_checkpoint=previous[f"combined_{seed}"])
        for arm, logits in scores.items():
            curves[arm].append(fold_curve(logits, values, folds, arm))
            if arm in raw:
                p = expit(logits[:, 0].astype(float))
                acc, cost, _ = outcomes(p, 0, ts > PREFIX, ys, yb, ts, tb)
                raw[arm].append(dict(accuracy=acc.mean(), cost=cost.mean(), early=p.mean()))
    systems, comparisons = compare(curves, 5 * tb, PAIRS, 73115)
    for arm, series in raw.items():
        systems[arm]["raw"] = {k: float(np.mean([p[k] for p in series])) for k in series[0]}
    mean_price = np.stack([pilot[f"calibration_{seed}"] for seed in SEEDS])[:, :, 2].mean(axis=0)
    save(RESULT / "budget-pilot.json", dict(n=len(values), budget=budget, systems=systems,
         comparisons=comparisons, mean_training_price_by_refresh=mean_price.tolist()))


if __name__ == "__main__":
    main()
