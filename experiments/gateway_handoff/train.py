"""Supervised warm-up and reward fine-tuning of Laya on paired solver outcomes."""
import argparse
import gc
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import CBIG, LAMBDA, PREFIX, WORK, load, save
from environment import outcomes
from laya_policy import Policy, feature_path, state_text

ARMS = ("gateway", "handoff", "combined", "sft", "grpo", "handoff_masked", "combined_masked")
SEEDS = list(range(6101, 6106))
STEPS = (25, 50, 75, 100)


class Bank:
    def __init__(self, split):
        splits = (split,) if isinstance(split, str) else split
        self.rows = [r for part in splits for r in load(WORK / "banks" / f"{part}.json.gz")]
        self.ids = np.array([r["id"] for r in self.rows])
        self.eligible = np.array([r["ts"] > PREFIX for r in self.rows])
        self.values = np.array([[r[k] for k in ("ys", "yb", "ts", "tb")] for r in self.rows], dtype=np.float32)
        self.paths = {}
        for stage in ("entry", "late", "masked"):
            self.paths[stage] = [feature_path(state_text(r, stage), stage) if stage == "entry" or r["prefix"] else None
                                 for r in self.rows]

    def logits(self, policy, idx, arm):
        device = policy.device
        timing = arm.removesuffix("_masked")
        active = [("entry", 0, j) for j in range(len(idx))] if timing != "handoff" else []
        if timing in ("combined", "handoff"):
            stage = "masked" if arm.endswith("_masked") else "late"
            active += [(stage, 1, j) for j, i in enumerate(idx) if self.eligible[i]]
        if not active:
            return torch.zeros((len(idx), 2), device=device)
        states = [(stage, self.paths[stage][idx[j]]) for stage, _, j in active]
        scores = policy.predict(states)
        positions = torch.tensor([2*j + col for _, col, j in active], device=device)
        return scores.new_zeros(len(idx)*2).index_copy(0, positions, scores).view(-1, 2)

    @torch.inference_mode()
    def score(self, policy, arm, indices=None, batch=16):
        indices = np.arange(len(self.rows)) if indices is None else np.asarray(indices)
        logits = np.zeros((len(self.rows), 2), dtype=np.float32)
        timing = arm.removesuffix("_masked")
        late = "masked" if arm.endswith("_masked") else "late"
        stages = (("entry", 0),) if timing not in ("handoff", "combined") else (
            ((late, 1),) if timing == "handoff" else (("entry", 0), (late, 1)))
        for stage, column in stages:
            available = [i for i in indices if self.paths[stage][i] is not None]
            available.sort(key=lambda i: len(state_text(self.rows[i], stage)))
            for start in range(0, len(available), batch):
                ids = available[start:start+batch]
                values = policy.predict([(stage, self.paths[stage][i]) for i in ids])
                logits[ids, column] = values.cpu().numpy()
        return logits


def checkpoint(seed, arm, step):
    return WORK / "checkpoints" / str(seed) / f"{arm}-{step}.pt"


def scores_file(split, seed, arm, step):
    return WORK / "predictions" / split / f"{seed}-{arm}-{step}.npz"


def write_scores(split, seed, arm, step, bank, logits):
    path = scores_file(split, seed, arm, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez_compressed(out, ids=bank.ids, logits=logits)
    os.replace(tmp, path)


def save_weights(policy, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({k: p.detach().cpu() for k, p in policy.learned().items()}, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def restore(policy, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    params = policy.learned()
    if state.keys() != params.keys():
        raise ValueError("Adapter and scorer state does not match the model")
    for key, param in params.items():
        param.copy_(state[key])


def optimizer(policy):
    return torch.optim.AdamW(list(policy.learned().values()), lr=1e-4, weight_decay=0.01)


def update(policy, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(list(policy.learned().values()), 1.0, error_if_nonfinite=True)
    opt.step()
    return norm.item()


def warm_up(policy, bank, seed, audit):
    # The native handoff trainer concatenates GSM8K before MATH for the holdout draw.
    pool = np.array([i for ds in ("gsm8k", "math") for i, r in enumerate(bank.rows)
                     if r["role"] == "warm" and r["dataset"] == ds])
    permutation = np.random.default_rng(40202).permutation(pool)
    subset = np.random.default_rng(seed).permutation(permutation[len(pool)//10:])
    opt = optimizer(policy)
    norm = 0.
    for start in range(0, len(subset), 16):
        idx = subset[start:start+16]
        logits = bank.logits(policy, idx, "gateway")[:, 0]
        y = torch.as_tensor((bank.values[idx, 0] == 0) & (bank.values[idx, 1] == 1),
                            dtype=torch.float32, device=policy.device)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=logits.new_tensor(3.0))
        norm += update(policy, opt, loss)
    audit.update(warm_training_ids=[bank.rows[i]["id"] for i in subset],
                 warm_gradient_norm_sum=norm)
    save_weights(policy, checkpoint(seed, "warm", 0))


def bernoulli_kl(logit, reference):
    p = logit.sigmoid()
    return (p * (F.logsigmoid(logit)-F.logsigmoid(reference))
            + (1-p) * (F.logsigmoid(-logit)-F.logsigmoid(-reference)))


def episode_loss(logits, ref, values, arm, *, price=LAMBDA):
    arm = arm.removesuffix("_masked")
    ys, yb, ts, tb = values.T
    eligible = (ts > PREFIX).float()
    entry, late = logits.T
    p = entry.sigmoid() if arm != "handoff" else torch.zeros_like(entry)
    q = late.sigmoid() if arm in ("handoff", "combined") else torch.zeros_like(late)
    correct, cost, _ = outcomes(p, q, eligible, ys, yb, ts, tb)
    reward = correct - price * cost / CBIG
    gap = (yb-ys) - price * (5*tb-ts) / CBIG
    if arm == "sft":
        ce = F.binary_cross_entropy_with_logits(entry, (gap > 0).float(), reduction="none")
        return (gap.abs() * ce).mean()
    if arm == "grpo":
        choices = torch.bernoulli(p.detach()[:, None].expand(-1, 8))
        observed = (ys-price*ts/CBIG)[:, None] + choices * gap[:, None]
        centered = observed-observed.mean(dim=1, keepdim=True)
        logp = choices*F.logsigmoid(entry[:, None]) + (1-choices)*F.logsigmoid(-entry[:, None])
        ratio = (logp-logp.detach()).exp()
        reward = torch.minimum(ratio*centered, ratio.clamp(0.8, 1.2)*centered).mean(1)
    penalty = bernoulli_kl(entry, ref[:, 0]) if arm != "handoff" else torch.zeros_like(p)
    if arm in ("combined", "handoff"):
        penalty = penalty + (1-p)*eligible*bernoulli_kl(late, ref[:, 1])
    return -(reward - 0.02*penalty).mean()


def draws(bank, seed):
    rng = np.random.default_rng(seed)
    ids = []
    for ds, n in (("math", 600), ("gsm8k", 200)):
        pool = [i for i, r in enumerate(bank.rows) if r["role"] == "rl" and r["dataset"] == ds]
        ids.extend(rng.choice(pool, n, replace=True))
    rng.shuffle(ids)
    return np.array(ids).reshape(100, 8)


def fit_seed(train, dev, seed, arms):
    start = time.monotonic()
    policy = Policy()
    policy.adapt(seed)
    audit_path = WORK / "training" / f"{seed}.json"
    audit = load(audit_path) if audit_path.exists() else {}
    audit.update(seed=seed, trainable_parameters=sum(p.numel() for p in policy.learned().values()),
                 model_parameters=sum(p.numel() for p in policy.model.parameters()), gpu=torch.cuda.get_device_name())
    if seed == SEEDS[0] and not scores_file("dev", 0, "frozen", 0).exists():
        write_scores("dev", 0, "frozen", 0, dev, dev.score(policy, "gateway"))
    if not checkpoint(seed, "warm", 0).exists():
        warm_up(policy, train, seed, audit)
        save(audit_path, audit)
    restore(policy, checkpoint(seed, "warm", 0))
    if not scores_file("dev", seed, "warm", 0).exists():
        write_scores("dev", seed, "warm", 0, dev, dev.score(policy, "gateway"))
    batches = draws(train, seed)
    reference = train.score(policy, "combined", np.unique(batches))
    masked_reference = train.score(policy, "combined_masked", np.unique(batches))
    audit["rl_draws"] = [[train.rows[i]["id"] for i in idx] for idx in batches]
    save(audit_path, audit)
    print(f"seed {seed} warm checkpoint ready ({time.monotonic()-start:.1f}s)", flush=True)
    for arm in arms:
        if scores_file("dev", seed, arm, 100).exists() and checkpoint(seed, arm, 100).exists():
            continue
        restore(policy, checkpoint(seed, "warm", 0))
        torch.manual_seed(seed)
        opt = optimizer(policy)
        gradients, losses = [], []
        initial = {k: p.detach().clone() for k, p in policy.learned().items()}
        for step, idx in enumerate(batches, 1):
            logits = train.logits(policy, idx, arm)
            prior = masked_reference if arm.endswith("_masked") else reference
            ref = torch.tensor(prior[idx], device=policy.device)
            vals = torch.tensor(train.values[idx], device=policy.device)
            loss = episode_loss(logits, ref, vals, arm)
            gradients.append(update(policy, opt, loss) if loss.requires_grad else 0.)
            losses.append(loss.item())
            if step in STEPS:
                save_weights(policy, checkpoint(seed, arm, step))
                write_scores("dev", seed, arm, step, dev, dev.score(policy, arm))
                print(f"seed {seed} {arm} {step}  elapsed={time.monotonic()-start:.1f}s", flush=True)
        deltas = {k: (p.detach()-initial[k]).norm().item() for k, p in policy.learned().items()}
        if not any(v > 0 for k, v in deltas.items() if ".up." in k):
            raise RuntimeError("Encoder adapters did not change")
        audit.setdefault("arms", {})[arm] = dict(loss=losses, gradient_norm=gradients, parameter_delta=deltas)
        save(audit_path, audit)
    del policy
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    training, development = Bank("train"), Bank("dev")
    for value in args.seeds:
        fit_seed(training, development, value, args.arms)
