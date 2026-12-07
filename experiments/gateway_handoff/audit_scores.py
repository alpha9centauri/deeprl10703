"""Replay the frozen policies on the RL pool and recover each seed's actual draws."""
import numpy as np
import torch

from data import HERE, WORK, load
from freeze import file_hash
from train import Bank, SEEDS, checkpoint, draws, restore
from worker_aware import OUT, SCALE, model_for, prior


def main():
    result = HERE / "results"
    freeze = load(result / "worker-freeze.json")
    original = load(result / "freeze.json")
    if file_hash(WORK / "banks/train.json.gz") != original["train_sha256"]:
        raise ValueError("Training bank differs from the original experiment")
    bank = Bank("train")
    pool = np.array([i for i, row in enumerate(bank.rows) if row["role"] == "rl"])
    fixed = prior(bank, bank, "train")[pool]
    output = dict(ids=bank.ids[pool], outcomes=bank.values[pool], prior=fixed,
                  dataset=np.array([bank.rows[i]["dataset"] for i in pool]))
    for j, seed in enumerate(SEEDS):
        samples = draws(bank, seed)
        actual = load(WORK / "training" / f"{seed}.json")["rl_draws"]
        np.testing.assert_array_equal(bank.ids[samples], actual)
        output[f"draws_{seed}"] = np.searchsorted(pool, samples.ravel())
        model = model_for(seed)
        warm = bank.score(model, "combined", pool)[pool]
        for arm in ("gateway", "combined"):
            path = OUT / str(seed) / f"{arm}.pt"
            if file_hash(path) != freeze["arms"][arm][j]["checkpoint_sha256"]:
                raise ValueError(f"Unrecognized {arm} checkpoint for seed {seed}")
            restore(model, path)
            raw = bank.score(model, arm, pool)[pool]
            output[f"{arm}_{seed}"] = fixed + SCALE * (raw - warm)
        path = checkpoint(seed, "gateway", original["arms"]["gateway"]["step"])
        if file_hash(path) != original["arms"]["gateway"]["configs"][j]["checkpoint_sha256"]:
            raise ValueError(f"Unrecognized original gateway checkpoint for seed {seed}")
        restore(model, path)
        output[f"plain_{seed}"] = bank.score(model, "gateway", pool)[pool, 0]
        output[f"warm_{seed}"] = warm[:, 0]
        del model
        torch.cuda.empty_cache()
        print(f"Replayed the RL pool for seed {seed}", flush=True)
    np.savez_compressed(result / "audit-training-scores.npz", **output)


if __name__ == "__main__":
    main()
