"""Select trained policies and thresholds using development outcomes only."""
import hashlib
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from data import CBIG, HERE, LAMBDA, WORK, load, save
from operating import FRACTION, MIXES, RATES, at_budget, frontier, thresholds
from prompt_baseline import scores as prompt_scores
from train import ARMS, SEEDS, STEPS, Bank, checkpoint, scores_file, write_scores

RESULT = HERE / "results"


def ridge_scores(train, bank):
    sys.path.insert(0, str(HERE.parent / "gateway_final"))
    from policies import features
    scaler = StandardScaler()
    X = features(train.rows, "A", scaler, fit=True)
    ys, yb, ts, tb = train.values.T
    target = np.column_stack([yb-ys, 5*tb-ts])
    estimator = Ridge(alpha=1.0, solver="lsqr", tol=1e-7).fit(X, target)
    gain, cost = estimator.predict(features(bank.rows, "A", scaler)).T
    return np.column_stack([gain-LAMBDA*cost/CBIG, np.zeros(len(gain))])


def predictions(bank, split, seed, arm, step):
    with np.load(scores_file(split, seed, arm, step), allow_pickle=False) as arr:
        if not np.array_equal(bank.ids, arr["ids"]):
            raise ValueError(f"{split}/{arm}/{seed}: mismatched question IDs")
        return arr["logits"]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    output = RESULT / "freeze.json"
    if output.exists():
        raise FileExistsError("The development choices have already been frozen")
    dev = Bank("dev")
    train = Bank("train")
    if set(dev.ids) & set(train.ids):
        raise ValueError("Training and development overlap")
    write_scores("dev", 0, "ridge", 0, dev, ridge_scores(train, dev))
    write_scores("dev", 0, "a1", 0, dev, prompt_scores(train, dev, "dev"))
    target = FRACTION*5*dev.values[:, 3].astype(float).mean()
    chosen = {}
    table = []
    for arm in (*ARMS, "warm", "frozen", "ridge", "a1"):
        seeds = SEEDS if arm in (*ARMS, "warm") else [0]
        best = None
        for step in STEPS if arm in ARMS else [0]:
            for mix in MIXES if arm.removesuffix("_masked") == "combined" else [0.5]:
                scores, configs = [], []
                for seed in seeds:
                    logits = predictions(dev, "dev", seed, arm, step)
                    cut = thresholds(logits, dev.values, arm, mix)
                    acc, cst = frontier(logits, dev.values, cut)
                    c = cst.mean(0, dtype=float)
                    score = float(at_budget(acc.mean(0, dtype=float), c, target))
                    params = checkpoint(seed, arm, step)
                    configs.append(dict(seed=seed, thresholds=cut.tolist(),
                                        deployment_index=int(np.argmin(abs(c-target))),
                                        checkpoint_sha256=file_hash(params) if params.exists() else None))
                    scores.append(score)
                mean = float(np.mean(scores))
                table.append(dict(arm=arm, step=step, mix=mix, accuracy=mean, seed_accuracy=scores))
                if best is None or mean > best["dev_accuracy"] + 1e-12:
                    best = dict(step=step, mix=mix, dev_accuracy=mean, configs=configs)
        chosen[arm] = best
    save(RESULT / "development.json", table)
    save(output, dict(budget_fraction=FRACTION, native_secondary_fraction=0.75, grid=RATES.tolist(),
                      seeds=SEEDS, arms=chosen, bootstrap_seed=70103, bootstrap_draws=5000,
                      train_sha256=file_hash(WORK/"banks/train.json.gz"),
                      dev_sha256=file_hash(WORK/"banks/dev.json.gz"),
                      development_target=target))
    print({k: (v["step"], round(v["dev_accuracy"]*100, 2)) for k, v in chosen.items()})


if __name__ == "__main__":
    main()
