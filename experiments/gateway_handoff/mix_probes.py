"""Measure which worker-state features predict each worker's correctness."""
import argparse
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from archive import digest
from data import CBIG, PREFIX, WORK, load, save
from mix_native import OUT, RESULT, prior, store_npz

COLUMNS = {"prompt": np.arange(32), "last": np.arange(66), "confidence": np.r_[0:32,64:66,98:100,132:134],
           "hidden": np.r_[0:64,66:98,100:132], "trajectory": np.arange(134)}


def fit():
    if (RESULT / "freeze.json").exists():
        raise FileExistsError("The supervised probes have been frozen")
    with np.load(RESULT / "native-priors.npz") as original:
        params = {k: original[k] for kind in ("prompt", "last", "trajectory") for k in (kind+"_coef", kind+"_bias")}
    bank = load(WORK / "banks/train.json.gz")
    with np.load(OUT / "design-train.npz") as design:
        np.testing.assert_array_equal(design["ids"], [r["id"] for r in bank])
        x = design["late_x"]
    warm = np.array([r["role"] == "warm" and r["dataset"] == "math" and r["ts"] > PREFIX for r in bank])
    v = np.array([[r[k] for k in ("ys","yb","ts","tb")] for r in bank])
    for kind in ("confidence", "hidden"):
        prior(params, kind, x[:, COLUMNS[kind]], warm, v)
    store_npz(RESULT / "worker-state-probes.npz", **params)


def evaluate(split):
    if digest(RESULT / "worker-state-probes.npz") != load(RESULT / "freeze.json")["probe_sha256"]:
        raise ValueError("The supervised probes differ from the freeze")
    with np.load(RESULT / f"scores-{split}.npz") as src:
        ids, v = src["ids"], src["outcomes"].astype(float)
    eligible = v[:, 2] > PREFIX
    with np.load(OUT / f"design-{split}.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        x = design["late_x"][eligible].astype(float)
    y = v[eligible, :2]
    disagreement = y[:, 0] != y[:, 1]
    cost = (5*v[eligible, 3] + PREFIX - v[eligible, 2]) / CBIG
    report, errors = {}, []
    with np.load(RESULT / "worker-state-probes.npz") as params:
        for kind, columns in COLUMNS.items():
            pred = x[:, columns] @ params[kind + "_coef"].T + params[kind + "_bias"]
            probs = expit(pred[:, :2])
            err = np.square(probs-y)
            errors.append(err)
            r = {"disagreement_gain_auc":roc_auc_score(y[disagreement, 1], (probs[:, 1]-probs[:, 0])[disagreement]),
                 "cost_spearman":spearmanr(pred[:, 2], cost).statistic}
            for i, worker in enumerate(("small", "large")):
                r[worker] = dict(auc=roc_auc_score(y[:, i], probs[:, i]), brier=err[:, i].mean())
            report[kind] = r
    error = np.stack(errors, axis=1)
    improvement = (error[:, :1, :] - error).reshape(len(x), -1).astype(np.float32)
    rng = np.random.default_rng(75119)
    draws = []
    for start in range(0, 5000, 64):
        count = rng.multinomial(len(x), np.full(len(x),1/len(x)), min(64,5000-start)).astype(np.float32)
        draws.append((count @ improvement / len(x)).reshape(len(count), len(COLUMNS), 2))
    limits = np.percentile(np.concatenate(draws), [2.5,97.5], axis=0)
    for j, kind in enumerate(COLUMNS):
        for i, worker in enumerate(("small", "large")):
            report[kind][worker]["brier_improvement"] = (error[:, 0, i] - error[:, j, i]).mean()
            report[kind][worker]["improvement_ci95"] = limits[:, j, i].tolist()
    save(RESULT / f"probes-{split}.json", dict(eligible=len(y), disagreements=int(disagreement.sum()), views=report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["fit", "evaluate"])
    ap.add_argument("--splits", nargs="+", default=["mixtest", "reserve", "test", "transfer"])
    args = ap.parse_args()
    if args.phase == "fit":
        fit()
    else:
        for split in args.splits:
            evaluate(split)
