"""Fit a worker-informed gateway with a training-time expected-cost constraint."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
import torch

from data import CBIG, HERE, WORK
from operating import FRACTION
from train import Bank, SEEDS, draws, episode_loss, optimizer, save_weights, update
from worker_aware import SCALE, model_for, prior


def calibration(logits, values, reference=None):
    ys, yb, ts, tb = values.astype(float).T
    cost_gap = 5 * tb - ts
    target = FRACTION * (5 * tb).mean()

    def excess(bias):
        return np.mean(ts + expit(logits + bias) * cost_gap) - target

    bias = brentq(excess, -50, 50)
    shifted = logits + bias
    probability = expit(shifted)
    sensitivity = probability * (1 - probability)
    reference = shifted if reference is None else reference
    denominator = (sensitivity * cost_gap / CBIG).mean()
    if denominator <= 0:
        raise ValueError("The cost does not increase with the fitted intercept")
    price = (sensitivity * (yb - ys - 0.02 * (shifted - reference))).mean() / denominator
    return bias, price


def main():
    result = HERE / "results"
    train, dev = Bank("train"), Bank("dev")
    t_prior = prior(train, train, "train")
    with np.load(result / "worker-development.npz") as published:
        np.testing.assert_array_equal(published["ids"], dev.ids)
        d_prior = published["prior_gateway_6101"]
    output = dict(ids=dev.ids, outcomes=dev.values)
    for seed in SEEDS:
        batches = draws(train, seed)
        sampled = batches.ravel()
        visited = np.unique(sampled)
        replay = train.values[sampled]
        model = model_for(seed)
        t_base = train.score(model, "gateway", visited)
        d_base = dev.score(model, "gateway")
        initial = t_prior[sampled, 0].astype(float)
        reference_bias, _ = calibration(initial, replay)
        reference = initial + reference_bias
        opt = optimizer(model)
        schedule = []
        for step in range(len(batches) + 1):
            if step % 10 == 0:
                current = initial
                if step:
                    raw = train.score(model, "gateway", visited)
                    current = initial + SCALE * (raw[sampled, 0] - t_base[sampled, 0])
                bias, price = calibration(current, replay, reference)
                schedule.append((step, bias, price))
            if step == len(batches):
                break
            idx = batches[step]
            fixed = torch.as_tensor(t_prior[idx], device=model.device)
            base = torch.as_tensor(t_base[idx], device=model.device)
            logits = fixed + SCALE * (train.logits(model, idx, "gateway") - base) + bias
            values = torch.as_tensor(train.values[idx], device=model.device)
            loss = episode_loss(logits, fixed + reference_bias, values, "gateway", price=price)
            update(model, opt, loss)
        dev_logits = d_prior + SCALE * (dev.score(model, "gateway") - d_base)
        dev_logits[:, 0] += bias
        output[f"budget_{seed}"] = dev_logits
        output[f"calibration_{seed}"] = np.array(schedule)
        save_weights(model, WORK / "budget-pilot" / f"gateway-{seed}.pt")
        del model
        torch.cuda.empty_cache()
        print(f"Finished budget-constrained training for seed {seed}", flush=True)
    np.savez_compressed(result / "budget-development.npz", **output)


if __name__ == "__main__":
    main()
