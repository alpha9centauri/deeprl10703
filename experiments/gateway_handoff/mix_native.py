"""Fit and apply worker-state priors on the original supervised MATH warm-up."""
import argparse

import numpy as np
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from data import CBIG, HERE, PREFIX, WORK

RESULT = HERE / "results/diversity"
OUT = WORK / "diversity"
PRICE = 0.14360579800901027
WIDTH = {"entry": 32, "prompt": 32, "last": 66, "trajectory": 134}


def store_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **values)
    tmp.replace(path)


def inputs(bank, split):
    with np.load(WORK / "embeddings" / f"{split}.npz") as p:
        np.testing.assert_array_equal(bank.ids, p["ids"])
        arrays = {"prompt": p["values"].astype(np.float32)}
    with np.load(WORK / "embeddings" / f"trajectory-{split}.npz") as p:
        lookup = {qid: i for i, qid in enumerate(p["ids"])}
        if set(lookup) != set(bank.ids[bank.eligible]):
            raise ValueError(f"Eligibility differs from the worker features for {split}")
        order = [lookup[qid] for qid in bank.ids[bank.eligible]]
        hidden, confidence = p["hidden"][order], p["surprisal"][order]
        for j in range(3):
            arrays[f"w{j}"] = hidden[:, j].astype(np.float32)
            arrays[f"u{j}"] = confidence[:, j]
    return arrays


def project(params, key, raw, mask=None):
    if mask is not None:
        if raw.shape[1] > 32:
            pca = PCA(32, random_state=0, svd_solver="randomized").fit(raw[mask])
            params[key + "_mean"] = pca.mean_
            params[key + "_components"] = pca.components_
        basis = params.get(key + "_components")
        projected = (raw - params[key + "_mean"]) @ basis.T if basis is not None else raw
        scale = StandardScaler().fit(projected[mask])
        params[key + "_center"] = scale.mean_
        params[key + "_scale"] = scale.scale_
    else:
        basis = params.get(key + "_components")
        projected = (raw - params[key + "_mean"]) @ basis.T if basis is not None else raw
    return ((projected - params[key + "_center"]) / params[key + "_scale"]).astype(np.float32)


def prior(params, kind, x, warm=None, values=None):
    key = kind + "_"
    if warm is not None:
        ys, yb, ts, tb = values[warm].T
        a, b = [LogisticRegression(C=1, max_iter=5000).fit(x[warm], y) for y in (ys, yb)]
        cost = Ridge(alpha=32).fit(x[warm], (5 * tb - ts + (0 if kind == "entry" else PREFIX)) / CBIG)
        params[key + "coef"] = np.vstack([a.coef_[0], b.coef_[0], cost.coef_])
        params[key + "bias"] = np.array([a.intercept_[0], b.intercept_[0], cost.intercept_])
    s, b, c = (x @ params[key + "coef"].T + params[key + "bias"]).T
    gain = expit(b) - expit(s) - PRICE * c
    if warm is not None:
        params[key + "gain_stats"] = [gain[warm].mean(), gain[warm].std()]
    mean, std = params[key + "gain_stats"]
    return ((gain - mean) / std).astype(np.float32)


def prepare(split, fit=False):
    from train import Bank
    bank = Bank(split)
    arrays = inputs(bank, split)
    if fit:
        if split != "train":
            raise ValueError("Only the original warm-up can fit state priors")
        params = {}
        warm = np.array([r["role"] == "warm" and r["dataset"] == "math" for r in bank.rows])
    else:
        with np.load(RESULT / "native-priors.npz") as f:
            params = dict(f)
        warm = None
    e = bank.eligible
    late_warm = warm[e] if fit else None
    x0 = project(params, "entry_prompt", arrays["prompt"], warm)
    blocks = [project(params, "late_prompt", arrays["prompt"][e], late_warm)]
    for j in (2, 0, 1):
        for key in (f"w{j}", f"u{j}"):
            blocks.append(project(params, key, arrays[key], late_warm))
    xl = np.column_stack(blocks)
    full = np.zeros((len(e), xl.shape[1]), dtype=np.float32)
    full[e] = xl
    data = dict(ids=bank.ids, entry_x=x0, late_x=full)
    for kind, width in WIDTH.items():
        if kind == "entry":
            data[kind] = prior(params, kind, x0, warm, bank.values)
        else:
            data[kind] = np.zeros(len(e), dtype=np.float32)
            data[kind][e] = prior(params, kind, xl[:, :width], late_warm, bank.values[e])
    if fit:
        store_npz(RESULT / "native-priors.npz", **params)
    store_npz(OUT / f"design-{split}.npz", **data)
    print(f"Prepared worker-state design for {split} ({len(e)} rows)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--fit", action="store_true")
    args = ap.parse_args()
    for s in args.splits:
        prepare(s, fit=args.fit and s == "train")
