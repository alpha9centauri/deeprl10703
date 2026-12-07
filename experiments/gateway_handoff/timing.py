"""Time an uncached trained Laya decision, including tokenization, on development."""
import time

import numpy as np
import torch

from data import PREFIX, save
from evaluate import committed_freeze
from freeze import RESULT, predictions
from laya_policy import Policy, state_text
from train import Bank, checkpoint, restore


def benchmark():
    config = committed_freeze()
    spec = config["arms"]["combined"]
    param = spec["configs"][0]
    seed = param["seed"]
    bank = Bank("dev")
    model = Policy()
    model.adapt(seed)
    restore(model, checkpoint(seed, "combined", spec["step"]))
    dev_logits = predictions(bank, "dev", seed, "combined", spec["step"])
    rng = np.random.default_rng(70104)
    result = dict(device=torch.cuda.get_device_name(), training_seed=seed, split="dev",
                  batch_size=1, sample_seed=70104, stages={})
    for j, stage in enumerate(("entry", "late")):
        pool = np.arange(len(bank.rows)) if j == 0 else np.where(bank.values[:, 2] > PREFIX)[0]
        indices = rng.choice(pool, 128, replace=False)
        texts = [state_text(bank.rows[i], stage) for i in indices]
        for txt in texts[:8]:
            model.live(txt, stage)
        wall, logits, windows = [], [], []
        for txt in texts:
            torch.cuda.synchronize()
            start = time.perf_counter()
            logit, window_count = model.live(txt, stage)
            torch.cuda.synchronize()
            wall.append(1000*(time.perf_counter()-start))
            logits.append(logit)
            windows.append(window_count)
        cut = param["thresholds"][j][param["deployment_index"]]
        values = np.asarray(logits)
        cached = dev_logits[indices, j]
        result["stages"][stage] = dict(n=len(indices), median_ms=float(np.median(wall)),
            p95_ms=float(np.percentile(wall, 95)), mean_windows=float(np.mean(windows)),
            native_cached_mean_abs_logit_error=float(np.mean(abs(values-cached))),
            deployment_decision_agreement=float(np.mean((values>cut)==(cached>cut))))
    save(RESULT/"controller-timing.json", result)
    print(result)


if __name__ == "__main__":
    benchmark()
