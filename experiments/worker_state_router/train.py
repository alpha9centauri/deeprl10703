"""Refit one published RL actor on its original draws and paired worker returns."""

import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from decision import COST_SCALE, HERE, LAYA_SCALE, LAYA_STAGE, PRICE, SEEDS, StateResidual, load_weights, restore
from evaluate import PREFIX
from laya_policy import Policy, feature_path, state_text


def bernoulli_kl(logit, reference):
    p = logit.sigmoid()
    return (p * (F.logsigmoid(logit) - F.logsigmoid(reference))
            + (1 - p) * (F.logsigmoid(-logit) - F.logsigmoid(-reference)))


def fit(seed, stage, cache_dir, output):
    with gzip.open(HERE / "inputs/train-states.json.gz", "rt") as file:
        rows = json.load(file)
    with gzip.open(HERE / "models/training.json.gz", "rt") as file:
        record = json.load(file)[str(seed)][stage]
    with np.load(HERE / "inputs/train.npz") as file:
        bank = dict(file)
    np.testing.assert_array_equal(bank["ids"], [row["id"] for row in rows])
    positions = {qid: i for i, qid in enumerate(bank["ids"])}
    draws = np.array([positions[qid] for qid in record["ids"]]).reshape(192, 16)
    late = stage == "checkpoint"
    if late and (bank["outcomes"][draws, 2] <= PREFIX).any():
        raise ValueError("The recorded checkpoint draws include a finished attempt.")

    policy = Policy()
    policy.adapt(seed)
    restore(policy, load_weights(seed)["reference"])
    observation = LAYA_STAGE[stage]
    policy.cache(cache_dir, rows, observation)
    paths = [feature_path(cache_dir, state_text(r, observation), observation) if not late or r["prefix"] else None for r in rows]
    head = StateResidual(stage, seed, policy.device)
    learned = policy.learned()
    parameters = list(learned.values()) + list(head.parameters())
    optimizer = torch.optim.AdamW(
        [dict(params=learned.values(), lr=1e-4), dict(params=head.parameters(), lr=1e-3)], weight_decay=0.01)
    x = torch.as_tensor(bank[stage + "_x"], device=policy.device)
    prior = torch.as_tensor(bank[stage + "_prior"], device=policy.device)
    reference = torch.as_tensor(bank[stage + "_reference"][SEEDS.index(seed)], device=policy.device)
    ys, yb, ts, tb = torch.as_tensor(bank["outcomes"], device=policy.device).T
    gain = (yb - ys) - PRICE * (5 * tb - ts + (PREFIX if late else 0)) / COST_SCALE
    reward_small = ys - PRICE * ts / COST_SCALE

    for batch in draws:
        optimizer.zero_grad(set_to_none=True)
        for indices in np.split(batch, 2):
            raw = policy.predict([(observation, paths[i]) for i in indices])
            logit = prior[indices] + LAYA_SCALE * (raw - reference[indices]) + head(x[indices]).squeeze(-1)
            reward = reward_small[indices] + logit.sigmoid() * gain[indices] - 0.02 * bernoulli_kl(logit, prior[indices])
            (-reward.sum() / len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        optimizer.step()

    output.parent.mkdir(parents=True, exist_ok=True)
    state = {"laya": {k: v.detach().cpu() for k, v in learned.items()}, "native": head.cpu().state_dict()}
    with NamedTemporaryFile(dir=output.parent) as temp:
        torch.save(state, temp)
        temp.flush()
        os.link(temp.name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--stage", choices=LAYA_STAGE, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Directory for reusable Laya activations.")
    parser.add_argument("--output", type=Path, required=True, help="New .pt file for this fit.")
    args = parser.parse_args()
    fit(args.seed, args.stage, args.cache_dir, args.output)
