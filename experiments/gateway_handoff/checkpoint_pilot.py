"""Test whether worker states improve a separately trained checkpoint policy."""
import argparse

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from data import CBIG, PREFIX, WORK, load, save
from operating import FRACTION, RATES, cuts, frontier
from pilot_analysis import compare, fold_curve
from training_audit import RESULT, SEEDS


def eligible_states(split):
    bank = load(WORK / "banks" / f"{split}.json.gz")
    ids = np.array([row["id"] for row in bank])
    rows = [i for i, row in enumerate(bank) if row["dataset"] == "math" and row["ts"] > PREFIX]
    with np.load(WORK / "embeddings" / f"{split}.npz") as features:
        np.testing.assert_array_equal(features["ids"], ids)
        prompt = features["values"][rows].astype(float)
    with np.load(WORK / "embeddings" / f"checkpoint-{split}.npz") as native:
        lookup = {qid: i for i, qid in enumerate(native["ids"])}
        if set(lookup) != set(ids[rows]):
            raise ValueError("Eligible worker states do not match the outcome bank")
        order = [lookup[qid] for qid in ids[rows]]
        prefix = native["hidden"][order].astype(float)
        surprisal = native["surprisal"][order].astype(float)
    return dict(ids=ids, rows=rows, prompt=prompt, prefix=prefix, surprisal=surprisal,
                warm=np.array([bank[i]["role"] == "warm" for i in rows]),
                values=np.array([[bank[i][k] for k in ("ys", "yb", "ts", "tb")] for i in rows], dtype=float))


def value_policy(x, dev_x, values, warm, price):
    ys, yb, ts, tb = values.T
    cost = (5 * tb + PREFIX - ts) / CBIG
    small, large = [LogisticRegression(C=1, max_iter=5000).fit(x[warm], y[warm]) for y in (ys, yb)]
    expense = Ridge(alpha=32).fit(x[warm], cost[warm])

    def gain(features):
        return (large.predict_proba(features)[:, 1] - small.predict_proba(features)[:, 1]
                - price * expense.predict(features))

    predicted = gain(x)
    center, scale = predicted[warm].mean(), predicted[warm].std()
    base = (predicted[~warm] - center) / scale
    dev_base = (gain(dev_x) - center) / scale
    advantage = (yb - ys - price * cost)[~warm]
    design = np.column_stack([x[~warm], np.ones((~warm).sum())])
    dev_design = np.column_stack([dev_x, np.ones(len(dev_x))])

    def objective(w):
        correction = design @ w
        z = base + correction
        p = expit(z)
        kl = p * correction + np.logaddexp(0, base) - np.logaddexp(0, z)
        loss = -(p * advantage - 0.02 * kl).mean() + 0.025 * (w @ w)
        gradient = -(p * (1 - p) * (advantage - 0.02 * correction)) @ design / len(p) + 0.05 * w
        return loss, gradient

    fit = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True,
                   options=dict(maxiter=50, gtol=1e-8, ftol=1e-12))
    if not fit.success:
        raise ValueError(f"Checkpoint correction failed to converge: {fit.message}")
    return dev_base, dev_base + dev_design @ fit.x


def fit_heads():
    train, dev = eligible_states("train"), eligible_states("dev")
    warm = train["warm"]
    blocks, dev_blocks = [], []
    for key in ("prompt", "prefix", "surprisal"):
        x, xx = train[key], dev[key]
        if key != "surprisal":
            pca = PCA(n_components=32, random_state=0, svd_solver="randomized").fit(x[warm])
            x, xx = pca.transform(x), pca.transform(xx)
        scaler = StandardScaler().fit(x[warm])
        blocks.append(scaler.transform(x))
        dev_blocks.append(scaler.transform(xx))
    with np.load(RESULT / "budget-development.npz") as previous:
        np.testing.assert_array_equal(previous["ids"], dev["ids"])
        price = np.mean([previous[f"calibration_{s}"][0, 2] for s in SEEDS])
    output = dict(ids=dev["ids"], price=price, warm_n=warm.sum(), rl_n=(~warm).sum())
    for name, width in (("prompt", 1), ("prefix", 3)):
        initial, updated = value_policy(np.column_stack(blocks[:width]), np.column_stack(dev_blocks[:width]),
                                        train["values"], warm, price)
        for label, values in ((name + "_initial", initial), (name, updated)):
            all_rows = np.zeros(len(dev["ids"]))
            all_rows[dev["rows"]] = values
            output[label] = all_rows
    np.savez_compressed(RESULT / "prefix-development.npz", **output)


def checkpoint_curve(entry, checkpoint, values, folds, entry_rate):
    scores = np.column_stack([entry, checkpoint])
    grid = {k: np.empty((len(values), len(RATES)), dtype=np.float32)
            for k in ("accuracy", "cost", "early", "late")}
    for train, validation in (folds, folds[::-1]):
        early_cut = cuts(entry[train], [entry_rate])[0]
        risk = (entry[train] <= early_cut) & (values[train, 2] > PREFIX)
        late_cut = cuts(checkpoint[train][risk], RATES)
        threshold = np.stack([np.full(len(RATES), early_cut), late_cut])
        trace = frontier(scores[validation], values[validation], threshold, details=True)
        for key in grid:
            grid[key][validation] = trace[key]
    return grid


def analyze():
    with np.load(RESULT / "worker-development.npz") as src:
        published = dict(src)
    with np.load(RESULT / "budget-development.npz") as src:
        np.testing.assert_array_equal(src["ids"], published["ids"])
        values = src["outcomes"].astype(float)
    with np.load(RESULT / "prefix-development.npz") as src:
        checkpoints = dict(src)
    np.testing.assert_array_equal(checkpoints["ids"], published["ids"])
    folds = np.array_split(np.random.default_rng(73114).permutation(len(values)), 2)
    curves = {"gateway": []}
    for seed in SEEDS:
        entry = published[f"gateway_{seed}"]
        curves["gateway"].append(fold_curve(entry, values, folds, "gateway"))
        for timing, rate in (("combined", 0.2), ("handoff", 0)):
            for kind in ("prompt", "prefix", "prefix_initial"):
                name = timing + "_" + kind
                series = checkpoint_curve(entry[:, 0], checkpoints[kind], values, folds, rate)
                curves.setdefault(name, []).append(series)
                reference = curves[timing + "_prompt"][-1]["early"]
                np.testing.assert_array_equal(series["early"], reference)
    pairs = (("combined_prefix", "combined_prompt"), ("combined_prefix", "gateway"),
             ("combined_prefix", "combined_prefix_initial"), ("handoff_prefix", "handoff_prompt"),
             ("handoff_prefix", "handoff_prefix_initial"), ("combined_prefix", "handoff_prefix"))
    systems, comparisons = compare(curves, 5 * values[:, 3], pairs, 73116)
    save(RESULT / "prefix-pilot.json", dict(n=len(values), budget=FRACTION * 5 * values[:, 3].mean(),
         warm_n=int(checkpoints["warm_n"]), rl_n=int(checkpoints["rl_n"]), price=float(checkpoints["price"]),
         systems=systems, comparisons=comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", help="Fit the supervised and reward-trained checkpoint heads")
    if parser.parse_args().fit:
        fit_heads()
    analyze()
