"""Train and score Laya entry and checkpoint actors on paired worker returns."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn

from data import CBIG, PREFIX, ROOT, load, save
from mix_native import OUT, PRICE, RESULT, WIDTH, store_npz
from train import Bank, SEEDS, bernoulli_kl, checkpoint
from worker_aware import SCALE, model_for

RECIPES = ("historical", "historical_enriched", "expanded", "enriched", "corrected")
ACTORS = [(r, k) for r in RECIPES for k in ("entry", "trajectory")] + [
    ("enriched", "prompt"), ("enriched", "last")]
STEPS, BATCH = 192, 16


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def asset(seed, recipe, kind):
    return OUT / "actors" / str(seed) / f"{recipe}-{kind}.pt"


def design(bank, splits):
    arrays = {}
    for split in splits:
        with np.load(OUT / f"design-{split}.npz") as batch:
            for k in batch.files:
                arrays.setdefault(k, []).append(batch[k])
    data = {k: np.concatenate(v) for k, v in arrays.items()}
    np.testing.assert_array_equal(bank.ids, data["ids"])
    return data


def sample(bank, seed, recipe, late):
    rng = np.random.default_rng(seed + 100000 * int(late))
    domains = np.array([r["dataset"] if r["role"] != "warm" else "warm" for r in bank.rows])
    ys, yb = bank.values[:, :2].T
    cells = (2 * ys + yb).astype(int)
    n = STEPS * BATCH
    sizes = {"math": 3*n//4, "gsm8k": n//4} if recipe.startswith("historical") else {
        "math": n//4, "numina": n//2, "gsm8k": n//4}
    indices, weights, populations = [], [], {}
    for name, size in sizes.items():
        ix = np.flatnonzero((domains == name) & (bank.eligible if late else True))
        counts = np.bincount(cells[ix], minlength=4)
        if not len(ix):
            raise ValueError(f"Empty RL source {name}")
        prob = np.full(len(ix), 1 / len(ix))
        if recipe in ("historical_enriched", "enriched", "corrected"):
            prob = 0.5 * prob + 0.5 / (np.count_nonzero(counts) * counts[cells[ix]])
        draw = rng.choice(len(ix), size=size, replace=True, p=prob)
        w = 1 / (len(ix) * prob[draw]) if recipe == "corrected" else np.ones(size)
        indices.extend(ix[draw])
        weights.extend(w)
        populations[name] = dict(pool_cells=counts.tolist(), draws=np.bincount(cells[ix[draw]], minlength=4).tolist(),
                                 unique=len(np.unique(draw)), pool_size=len(ix))
    perm = rng.permutation(n)
    idx, w = np.array(indices)[perm], np.array(weights, dtype=np.float32)[perm]
    report = dict(domains=populations, distinct=len(np.unique(idx)), draws=n,
                  cells=np.bincount(cells[idx], minlength=4).tolist(),
                  small_accuracy=float(ys[idx].mean()), large_accuracy=float(yb[idx].mean()),
                  weight_ess=float(w.sum(dtype=float)**2 / np.square(w.astype(float)).sum()),
                  draw_sha256=hashlib.sha256("\n".join(bank.ids[idx]).encode()).hexdigest())
    return idx.reshape(STEPS, BATCH), w.reshape(STEPS, BATCH), report


class StateResidual(nn.Sequential):
    def __init__(self, width, seed, device):
        torch.manual_seed(seed)
        super().__init__(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)
        self.to(device)


def stage(kind):
    return ("gateway", 0) if kind == "entry" else ("handoff", 1)


def warm_scores(split, bank, policy, seed, kind, ids=None):
    mode, col = stage(kind)
    path = OUT / "warm-scores" / f"{split}-{seed}-{mode}.npz"
    if path.exists():
        with np.load(path) as data:
            np.testing.assert_array_equal(data["ids"], bank.ids)
            return data["scores"]
    z = bank.score(policy, mode, indices=ids)[:, col]
    store_npz(path, ids=bank.ids, scores=z)
    return z


def worker_inputs(data, kind):
    return data["entry_x"] if kind == "entry" else data["late_x"][:, :WIDTH[kind]]


def fit_actor(bank, data, splits, seed, recipe, kind):
    path = asset(seed, recipe, kind)
    if path.exists() and path.with_suffix(".json.gz").exists():
        return
    mode, col = stage(kind)
    observation = "late" if col else "entry"
    model = model_for(seed)
    usable = np.array([r["role"] != "warm" for r in bank.rows])
    baseline = warm_scores("-".join(splits), bank, model, seed, kind, np.flatnonzero(usable))
    head = StateResidual(WIDTH[kind], seed, model.device)
    parameters = list(model.learned().values()) + list(head.parameters())
    optimizer = torch.optim.AdamW([dict(params=model.learned().values(), lr=1e-4),
                                   dict(params=head.parameters(), lr=1e-3)], weight_decay=0.01)
    x = torch.as_tensor(worker_inputs(data, kind), device=model.device)
    prior = torch.as_tensor(data[kind], device=model.device)
    ref = torch.as_tensor(baseline, device=model.device)
    ys, yb, ts, tb = torch.as_tensor(bank.values, device=model.device).T
    gap = (yb - ys) - PRICE * (5 * tb - ts + (PREFIX if col else 0)) / CBIG
    reward_small = ys - PRICE * ts / CBIG
    draws, weights, report = sample(bank, seed, recipe, bool(col))
    initial = {k: p.detach().clone() for k, p in model.learned().items() if ".up." in k}
    losses, norms = [], []
    for indices, weight in zip(draws, weights, strict=True):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for idx, w in zip(np.split(indices, 2), np.split(weight, 2), strict=True):
            raw = model.predict([(observation, bank.paths[observation][i]) for i in idx])
            z = prior[idx] + SCALE * (raw - ref[idx]) + head(x[idx]).squeeze(-1)
            reward = reward_small[idx] + z.sigmoid() * gap[idx] - 0.02 * bernoulli_kl(z, prior[idx])
            loss = -(torch.as_tensor(w, device=model.device) * reward).sum() / BATCH
            loss.backward()
            total += loss.item()
        norms.append(torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True).item())
        optimizer.step()
        losses.append(total)
    delta = sum((model.learned()[k] - p).detach().float().square().sum().item() for k, p in initial.items())**0.5
    if not delta > 0 or not head[-1].weight.detach().norm().item() > 0:
        raise ValueError("A trained branch did not update")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(laya={k: p.detach().cpu() for k, p in model.learned().items()},
                    native={k: p.cpu() for k, p in head.state_dict().items()}), tmp)
    tmp.replace(path)
    report.update(recipe=recipe, kind=kind, seed=seed, losses=losses, gradient_norms=norms,
                  adapter_up_delta=delta, checkpoint_sha256=digest(path), ids=bank.ids[draws.ravel()].tolist())
    save(path.with_suffix(".json.gz"), report)
    print(f"Trained seed {seed} {recipe} {kind}; {report['distinct']} distinct cases", flush=True)


def score(split):
    heldout = split in ("mixtest", "reserve", "test", "transfer")
    lock = load(RESULT / "freeze.json") if heldout else None
    if heldout:
        path = RESULT / "freeze.json"
        committed = subprocess.check_output(["git", "show", "HEAD:" + str(path.relative_to(ROOT))], cwd=ROOT)
        if path.read_bytes() != committed or digest(RESULT / "questions.json.gz") != lock["questions_sha256"]:
            raise ValueError("The evaluation manifest or committed freeze differs")
    if heldout and digest(RESULT / "native-priors.npz") != lock["prior_sha256"]:
        raise ValueError("Native priors differ from the freeze")
    bank = Bank(split)
    data = design(bank, [split])
    output = dict(ids=bank.ids, outcomes=bank.values, **{"prior_" + k: data[k] for k in WIDTH})
    all_scores = {f"{r}_{k}": [] for r, k in ACTORS}
    for seed in SEEDS:
        if heldout and digest(checkpoint(seed, "warm", 0)) != lock["warm_actors"][str(seed)]:
            raise ValueError(f"The Laya reference differs from its frozen weights for seed {seed}")
        model = model_for(seed)
        baseline = {stage(k)[0]: warm_scores(split, bank, model, seed, k) for k in ("entry", "trajectory")}
        for recipe, kind in ACTORS:
            mode, col = stage(kind)
            path = asset(seed, recipe, kind)
            name = f"{recipe}_{kind}"
            if heldout and digest(path) != lock["actors"][name][str(seed)]:
                raise ValueError(f"Actor differs from freeze: {name}/{seed}")
            state = torch.load(path, weights_only=True, map_location="cpu")
            params = model.learned()
            if params.keys() != state["laya"].keys():
                raise ValueError("Laya checkpoint parameters differ")
            head = StateResidual(WIDTH[kind], seed, model.device)
            head.load_state_dict(state["native"])
            with torch.inference_mode():
                for key, param in params.items():
                    param.copy_(state["laya"][key])
                native = head(torch.as_tensor(worker_inputs(data, kind), device=model.device)).flatten().cpu().numpy()
                raw = bank.score(model, mode)[:, col]
                z = data[kind] + SCALE * (raw - baseline[mode]) + native
                if col:
                    z[~bank.eligible] = 0
            all_scores[name].append(z)
        print(f"Scored {split} seed {seed}", flush=True)
    output.update({k: np.stack(v) for k, v in all_scores.items()})
    store_npz(RESULT / f"scores-{split}.npz", **output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["fit", "score"])
    ap.add_argument("--recipes", nargs="+", choices=RECIPES, default=list(RECIPES))
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    ap.add_argument("--splits", nargs="+", choices=["dev", "mixdev", "mixtest", "reserve", "test", "transfer"])
    args = ap.parse_args()
    if args.phase == "fit":
        if (RESULT / "freeze.json").exists():
            raise FileExistsError("The final actors are frozen")
        splits = ["train"] if all(r.startswith("historical") for r in args.recipes) else ["train", "mixtrain"]
        with (OUT / "training.lock").open("a") as gpu:
            fcntl.flock(gpu, fcntl.LOCK_EX)
            bank = Bank(splits)
            data = design(bank, splits)
            for seed in args.seeds:
                for recipe, kind in ACTORS:
                    if recipe in args.recipes:
                        fit_actor(bank, data, splits, seed, recipe, kind)
    else:
        for split in args.splits or ["dev", "mixdev"]:
            score(split)
