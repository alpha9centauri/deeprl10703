"""Evaluate MATH-selected policies on the historical GSM8K test split."""
import argparse

import numpy as np

from archive import pack
from data import HERE, WORK, load, save
from operating import frontier, random_at

RESULT = HERE / "results"
ARMS = ("gateway", "handoff", "combined")


def predict():
    from evaluate import committed_freeze
    from freeze import file_hash
    from train import Bank, Policy, checkpoint, restore

    spec = committed_freeze()
    test = Bank("transfer")
    if set(test.ids) & (set(Bank("train").ids) | set(Bank("dev").ids) | set(Bank("test").ids)):
        raise ValueError("GSM8K test overlaps another split")
    model = Policy()
    model.adapt(spec["seeds"][0])
    scores = {}
    for name in ARMS:
        runs = []
        for params in spec["arms"][name]["configs"]:
            seed = params["seed"]
            path = checkpoint(seed, name, spec["arms"][name]["step"])
            if file_hash(path) != params["checkpoint_sha256"]:
                raise ValueError("GSM8K checkpoint differs from the MATH freeze")
            restore(model, path)
            runs.append(test.score(model, name))
            print(f"Scored GSM8K {name} seed {seed}", flush=True)
        scores[name] = np.stack(runs)
    with (RESULT/"transfer-predictions.npz").open("wb") as f:
        np.savez_compressed(f, ids=test.ids, outcomes=test.values, **scores)
    raw = sorted((WORK/"raw/small/gsm8k_transfer").glob("*.json.gz"))
    if len(raw) != 28:
        raise ValueError("Incomplete GSM8K generation")
    pack(RESULT/"transfer-outputs.tar.gz", [*raw, WORK/"banks/transfer.json.gz"])


def supported_accuracy(y, cost, target):
    crossings = (cost[:, :, :-1] <= target[:, None, None]) & (cost[:, :, 1:] >= target[:, None, None])
    lo = crossings.argmax(-1)[:, :, None]
    c0, c1 = (np.take_along_axis(cost, lo+i, axis=-1)[:, :, 0] for i in (0,1))
    a0, a1 = (np.take_along_axis(y, lo+i, axis=-1)[:, :, 0] for i in (0,1))
    alpha = np.divide(target[:, None]-c0, c1-c0, out=np.zeros_like(c0), where=c1!=c0)
    return np.where(crossings.any(-1), a0+alpha*(a1-a0), np.nan)


def estimate():
    freeze = load(RESULT/"freeze.json")
    with np.load(RESULT/"transfer-predictions.npz", allow_pickle=False) as arr:
        data = dict(arr)
    values = data["outcomes"]
    ys, yb, ts, tb = values.T
    n = len(ys)
    grid, seeds = len(freeze["grid"]), len(freeze["seeds"])
    blocks = [np.column_stack([ys, yb, ts, 5*tb])]
    for name in ARMS:
        curves = [frontier(scores, values, np.asarray(c["thresholds"]))
                  for scores,c in zip(data[name], freeze["arms"][name]["configs"], strict=True)]
        blocks.append(np.stack(curves).transpose(2,0,1,3).reshape(n,-1))
    matrix = np.ascontiguousarray(np.concatenate(blocks, axis=1), dtype=np.float32)
    rng = np.random.default_rng(70105)
    output = {}
    for start in range(0, 2001, 64):
        m = min(64, 2001-start)
        counts = rng.multinomial(n, np.full(n, 1/n), size=m).astype(np.float32)
        seed_w = rng.multinomial(seeds, np.full(seeds,1/seeds), size=m)/seeds
        if start == 0:
            counts[0] = 1
            seed_w[0] = 1/seeds
        means = (counts@matrix).astype(float)/n
        s,b,cs,cb = means[:, :4].T
        target = cb*freeze["budget_fraction"]
        per_draw = dict(small=s, large=b, small_cost=cs, large_cost=cb, target=target,
                        random=random_at(s,b,cs,cb,target))
        pos = 4
        for name in ARMS:
            width = seeds*2*grid
            score, cost = means[:, pos:pos+width].reshape(m,seeds,2,grid).transpose(2,0,1,3)
            pos += width
            fixed = [c["deployment_index"] for c in freeze["arms"][name]["configs"]]
            per_draw[name] = (seed_w*supported_accuracy(score, cost, target)).sum(1)
            fixed_y = (seed_w*score[:,np.arange(seeds),fixed]).sum(1)
            fixed_c = (seed_w*cost[:,np.arange(seeds),fixed]).sum(1)
            per_draw[name+"_fixed"] = fixed_y
            per_draw[name+"_fixed_cost"] = fixed_c
            per_draw[name+"_fixed_minus_random"] = fixed_y-random_at(s,b,cs,cb,fixed_c)
        for a,b in (("gateway","random"),("combined","gateway"),("combined","handoff")):
            per_draw[a+"_minus_"+b] = per_draw[a]-per_draw[b]
        for k,v in per_draw.items():
            output.setdefault(k,[]).append(v)
    result = {}
    for k, parts in output.items():
        vals = np.concatenate(parts)
        subset = vals[1:][np.isfinite(vals[1:])]
        point = float(vals[0]) if np.isfinite(vals[0]) else None
        interval = np.percentile(subset,[2.5,97.5]).tolist() if point is not None and len(subset)>=1900 else None
        result[k] = dict(estimate=point, ci95=interval, bootstrap_supported=len(subset))
    save(RESULT/"gsm8k.json", dict(n=n, bootstrap_draws=2000, bootstrap_seed=70105, estimates=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    if parser.parse_args().score:
        predict()
    estimate()
