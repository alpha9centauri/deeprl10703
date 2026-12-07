"""Rebuild matched-cost estimates from the selected policies' saved action scores."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUDGET_FRACTION = 0.565
PREFIX = 256
SPLITS = {
    "math": ("MATH", "math", 75114),
    "gsm8k": ("GSM8K", "math", 75115),
    "math-reserve": ("MATH reserve", "math", 75113),
    "numina": ("Numina", "numina", 75112),
}
MODES = ("gateway", "handoff", "combined")
SYSTEMS = [f"{family}_{mode}" for family in ("rl", "supervised") for mode in MODES]
CONTRASTS = (
    [(f"rl_{mode}", "random") for mode in MODES]
    + [("rl_combined", "rl_gateway"), ("rl_combined", "rl_handoff")]
    + [(f"rl_{mode}", f"supervised_{mode}") for mode in MODES]
)


def bracket(cost, budget):
    """Use only cost to identify the first adjacent crossing of the target."""
    target = np.asarray(budget)[..., None]
    crossing = (cost[..., :-1] <= target) & (cost[..., 1:] >= target)
    if not crossing.any(axis=-1).all():
        raise ValueError("The frozen policies do not bracket the budget.")
    low = crossing.argmax(axis=-1)[..., None]
    first = np.take_along_axis(cost, low, axis=-1)
    second = np.take_along_axis(cost, low + 1, axis=-1)
    weight = np.divide(target - first, second - first, out=np.zeros_like(first), where=second != first)
    return low, weight


def between(curve, low, weight):
    first = np.take_along_axis(curve, low, axis=-1)
    second = np.take_along_axis(curve, low + 1, axis=-1)
    return (first + weight * (second - first)).squeeze(-1)


def blind_rate(cost_small, cost_large, budget):
    rate = (budget - cost_small) / (cost_large - cost_small)
    if not np.all((rate >= 0) & (rate <= 1)):
        raise ValueError("The direct workers do not bracket the budget.")
    return rate


def frontier(entry, checkpoint, cut, outcomes):
    small, large, small_tokens, large_tokens = outcomes.T[:, :, None]
    early = entry[:, None] > cut[0]
    late = (~early) & (small_tokens > PREFIX) & (checkpoint[:, None] > cut[1])
    delegated = early | late
    accuracy = np.where(delegated, large, small)
    cost = np.where(delegated, 5 * large_tokens, small_tokens) + PREFIX * late
    return {"accuracy": accuracy, "cost": cost, "early": early, "late": late}


def bootstrap(grid, endpoints, seed):
    n, systems, seeds, _, points = grid.shape
    matrix = grid.reshape(n, -1)
    rng = np.random.default_rng(seed)
    batches = []
    for start in range(0, 5000, 64):
        batch = min(64, 5000 - start)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=batch).astype(np.float32)
        seed_weights = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=batch) / seeds
        small, large, cs, cb = (counts @ endpoints / n).T
        target = BUDGET_FRACTION * cb
        means = (counts @ matrix).astype(float).reshape(batch, systems, seeds, 2, points) / n
        low, weight = bracket(means[:, :, :, 1], target[:, None, None])
        matched = between(means[:, :, :, 0], low, weight)
        random = small + blind_rate(cs, cb, target) * (large - small)
        batches.append(np.column_stack([(matched * seed_weights[:, None, :]).sum(axis=-1), random]))
    return np.concatenate(batches)


def evaluate(population, freeze):
    _, calibration, rng_seed = SPLITS[population]
    path = HERE / "inputs" / f"{population}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != freeze["scores"][population]["sha256"]:
        raise ValueError(f"Score checksum differs for {population}")
    with np.load(path) as source:
        data = dict(source)
    outcomes = data["outcomes"].astype(float)
    n = len(outcomes)
    if len(np.unique(data["ids"])) != n:
        raise ValueError(f"Repeated question ID in {population}")
    endpoints = outcomes.copy()
    endpoints[:, 3] *= 5
    small, large, cs, cb = endpoints.mean(axis=0)
    budget = BUDGET_FRACTION * cb
    calibration = freeze["calibration"][calibration]
    seeds = freeze["seeds"]
    points = len(calibration[SYSTEMS[0]][0]["cut"][0])
    grid = np.empty((n, len(SYSTEMS), len(seeds), 2, points), dtype=np.float32)
    per_seed, accuracies = [], []
    for j, system in enumerate(SYSTEMS):
        family, _ = system.split("_")
        entries = np.broadcast_to(data[f"{family}_entry"], (len(seeds), n))
        checkpoints = np.broadcast_to(data[f"{family}_checkpoint"], (len(seeds), n))
        for i, (seed, config) in enumerate(zip(seeds, calibration[system], strict=True)):
            curves = frontier(entries[i], checkpoints[i], np.asarray(config["cut"]), outcomes)
            grid[:, j, i, 0] = curves["accuracy"]
            grid[:, j, i, 1] = curves["cost"]
            means = {k: v.mean(axis=0, dtype=float) for k, v in curves.items()}
            low, weight = bracket(means["cost"], budget)
            row = {k: float(between(v, low, weight)) for k, v in means.items()}
            deploy = config["deployment"]
            per_seed.append(dict(population=population, system=system, seed=seed, **row,
                deployment_accuracy=means["accuracy"][deploy], deployment_cost=means["cost"][deploy]))
        accuracies.append(np.mean([row["accuracy"] for row in per_seed[-len(seeds):]]))
    random = small + blind_rate(cs, cb, budget) * (large - small)
    accuracies.append(random)
    names = SYSTEMS + ["random"]
    samples = bootstrap(grid, endpoints, rng_seed)
    operating = []
    for j, name in enumerate(names):
        lo, hi = np.percentile(samples[:, j], [2.5, 97.5])
        operating.append(dict(population=population, n=n, system=name, cost=budget,
                              accuracy=accuracies[j], ci_low=lo, ci_high=hi))
    contrasts = []
    for a, b in CONTRASTS:
        j, k = names.index(a), names.index(b)
        lo, hi = np.percentile(samples[:, j] - samples[:, k], [2.5, 97.5])
        contrasts.append(dict(population=population, first=a, second=b, difference=accuracies[j]-accuracies[k],
                              ci_low=lo, ci_high=hi))
    workers = dict(population=population, n=n, small_accuracy=small, small_cost=cs,
                   large_accuracy=large, large_cost=cb, random_large_rate=blind_rate(cs, cb, budget))
    return operating, contrasts, per_seed, [workers]


def main():
    freeze = json.loads((HERE / "models/freeze.json").read_text())
    tables = {name: [] for name in ("operating-points", "contrasts", "per-seed", "workers")}
    for population in SPLITS:
        for rows, estimates in zip(tables.values(), evaluate(population, freeze), strict=True):
            rows.extend(estimates)
    for name, rows in tables.items():
        with (HERE / "results" / f"{name}.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
