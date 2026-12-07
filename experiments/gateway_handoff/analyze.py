"""Reproduce matched-cost estimates from frozen thresholds and held-out logits."""
import csv

import numpy as np

from data import HERE, PREFIX, load, save
from environment import outcomes
from operating import at_budget, bracket, frontier, interpolate, random_at

RESULT = HERE / "results"
PRIMARY = (("gateway", "random"), ("combined", "gateway"), ("combined", "handoff"))
SECONDARY = (("gateway", "sft"), ("gateway", "warm"), ("gateway", "grpo"),
             ("gateway", "ridge"), ("gateway", "a1"), ("a1", "random"), ("ridge", "random"),
             ("handoff", "eligible_random"),
             ("handoff", "handoff_masked"), ("combined", "combined_masked"),
             ("combined", "random"), ("handoff", "random"), ("native", "native_budget_random"),
             ("native", "native_original_random"), ("native", "native_same_rate"),
             ("hybrid75", "native_random75"), ("hybrid75", "gateway75"),
             ("hybrid75", "random75"), ("combined", "timing_random"))


def average(array):
    return np.asarray(array).mean(0, dtype=np.float64)


def interval(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def oracle(ys, yb, cs, cb, target):
    """Fractional hindsight upper bound over the two direct worker outcomes."""
    big_cheaper = (cb < cs) | ((cb == cs) & (yb > ys))
    y = np.where(big_cheaper, yb, ys)
    cheapest = np.minimum(cs, cb)
    extra = np.sort(np.abs(cb-cs)[np.where(big_cheaper, ys, yb)>y]).astype(float)
    remaining = target*len(y)-cheapest.sum(dtype=float)
    if remaining < 0:
        raise ValueError("Oracle target is below the cheapest feasible worker assignment")
    cumulative = np.cumsum(extra)
    whole = int(np.searchsorted(cumulative, remaining, side="right"))
    used = cumulative[whole-1] if whole else 0.
    partial = min(1., (remaining-used)/extra[whole]) if whole < len(extra) else 0.
    used += partial*extra[whole] if whole < len(extra) else 0.
    return dict(accuracy=float((y.sum(dtype=float)+whole+partial)/len(y)), cost=float(average(cheapest)+used/len(y)))


def holm(pvalues):
    order = np.argsort(pvalues)
    result = np.empty(len(order))
    result[order] = np.minimum(1, np.maximum.accumulate(
        [pvalues[j]*(len(order)-k) for k, j in enumerate(order)]))
    return result.tolist()


def branch_data(data, freeze):
    traces = {}
    for arm, spec in freeze["arms"].items():
        traces[arm] = [frontier(scores, data["outcomes"], np.asarray(cfg["thresholds"]), details=True)
                       for cfg, scores in zip(spec["configs"], data[arm], strict=True)]
    native_y, native_c, native_h, _ = data["native"].T[:, :, None]
    _, big_y, _, big_t = data["outcomes"].T[:, :, None]
    traces["hybrid75"] = []
    for trace in traces["gateway"]:
        p = trace["early"]
        traces["hybrid75"].append(dict(accuracy=p*big_y+(1-p)*native_y,
                                      cost=p*5*big_t+(1-p)*native_c, early=p,
                                      native_handoffs=(1-p)*native_h))
    return traces


def summarize_traces(traces, freeze, target, larger):
    output, points = {}, {}
    for arm, seeds in traces.items():
        target_arm = larger if arm == "hybrid75" else target
        spec = freeze["arms"]["gateway" if arm == "hybrid75" else arm]
        items, deploy = [], []
        curves = []
        for trace, cfg in zip(seeds, spec["configs"], strict=True):
            means = {k: average(v) for k, v in trace.items()}
            idx, alpha = bracket(means["cost"], target_arm)
            items.append({k: float(interpolate(v, idx, alpha)) for k, v in means.items()})
            deploy.append({k: float(v[cfg["deployment_index"]]) for k, v in means.items()})
            curves.append({k: means[k].tolist() for k in ("cost", "accuracy")})
        agg = lambda rows: {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        output[arm] = dict(matched=agg(items), seed_accuracy=[r["accuracy"] for r in items],
                           deployed=agg(deploy), deployed_by_seed=deploy, frontier_by_seed=curves)
        points[arm] = np.array([r["accuracy"] for r in items])
    return output, points


def trained_operating_points(data):
    ys, yb, ts, tb = data["outcomes"].T
    cs, cb = average(ts), 5*average(tb)
    result = {}
    for name in ("gateway", "handoff", "combined", "sft", "grpo", "warm"):
        modes = {}
        for mode in ("sampled", "argmax"):
            rows = []
            for logits in data[name]:
                p, q = (1/(1+np.exp(-logits.astype(float))) if mode=="sampled" else (logits>0).astype(float)).T
                if name == "handoff":
                    p = np.zeros_like(p)
                if name not in ("handoff", "combined"):
                    q = np.zeros_like(q)
                correct, cost, late = outcomes(p, q, ts>PREFIX, ys, yb, ts, tb)
                rows.append([average(correct), average(cost), average(p), average(late)])
            acc, cost, early, late = np.mean(rows, axis=0)
            blind = random_at(average(ys), average(yb), cs, cb, cost) if cs<=cost<=cb else None
            modes[mode] = dict(accuracy=acc, cost=cost, early=early, late=late, random_accuracy=blind)
        result[name] = modes
    return result


def resample(traces, data, freeze):
    ys, yb, ts, tb = data["outcomes"].T
    yn, cn = data["native"].T[:2]
    so, co = data["old_small"].T
    original_native_rate = average(data["native"][:, 2])
    eligible = (ts > PREFIX).astype(np.float32)
    # Per-question baseline quantities are resampled together with all policies.
    basics = np.stack([ys, yb, ts, 5*tb, eligible*(yb-ys), eligible*(5*tb+PREFIX-ts), yn, cn, so, co], axis=1)
    blocks = [basics]
    layout = {}
    for name, seeds in traces.items():
        fields = ["accuracy", "cost"] + (["early"] if name == "combined" else [])
        values = np.stack([[s[k] for k in fields] for s in seeds], axis=1)  # field, seed, question, point
        layout[name] = (values.shape[0], values.shape[1], values.shape[3])
        blocks.append(np.moveaxis(values, 2, 0).reshape(len(ys), -1))
    matrix = np.ascontiguousarray(np.concatenate(blocks, axis=1), dtype=np.float32)
    del blocks
    n, seed_count = len(ys), len(freeze["seeds"])
    rng = np.random.default_rng(freeze["bootstrap_seed"])
    draws = freeze["bootstrap_draws"]
    results = {}
    for start in range(0, draws+1, 64):
        b = min(64, draws+1-start)
        counts = rng.multinomial(n, np.full(n, 1/n), size=b).astype(np.float32)
        seed_weights = rng.multinomial(seed_count, np.full(seed_count, 1/seed_count), size=b)/seed_count
        if start == 0:
            counts[0, :] = 1
            seed_weights[0, :] = 1/seed_count
        means = (counts @ matrix).astype(np.float64) / n
        n_basic = basics.shape[1]
        s, big, cs, cb, eligible_gain, eligible_cost, native, nc, small_old, cost_old = means[:, :n_basic].T
        target, larger = cb*freeze["budget_fraction"], cb*freeze["native_secondary_fraction"]
        rates = (target-cs)/eligible_cost
        if np.any((rates < 0) | (rates > 1)):
            raise ValueError("Checkpoint-eligible random cannot attain the target")
        batch = dict(small=s, large=big, native=native, random=random_at(s,big,cs,cb,target),
                     eligible_random=s+rates*eligible_gain, native_budget_random=random_at(s,big,cs,cb,nc),
                     native_original_random=random_at(small_old,big,cost_old,cb,nc),
                     native_same_rate=small_old+original_native_rate*(big-small_old),
                     random75=random_at(s,big,cs,cb,larger), native_random75=random_at(native,big,nc,cb,larger))
        pos = n_basic
        for name, shape in layout.items():
            width = int(np.prod(shape))
            chunk = means[:, pos:pos+width].reshape(b, *shape)
            pos += width
            accuracy, cost = chunk[:, 0], chunk[:, 1]
            def combine(values):
                return (values*seed_weights).sum(axis=1) if shape[1] == seed_count else values[:, 0]
            t = larger if name == "hybrid75" else target
            low, weight = bracket(cost, t[:, None])
            batch[name] = combine(interpolate(accuracy, low, weight))
            if name == "gateway":
                batch["gateway75"] = combine(at_budget(accuracy, cost, larger[:, None]))
            if name == "combined":
                p = interpolate(chunk[:, 2], low, weight)
                residual = t[:, None] - cs[:, None] - p*(cb-cs)[:, None]
                q = residual/((1-p)*eligible_cost[:, None])
                if np.any((q < 0) | (q > 1)):
                    raise ValueError("Timing-matched random cannot attain the target")
                batch["timing_random"] = combine(s[:, None]+p*(big-s)[:, None]+(1-p)*q*eligible_gain[:, None])
        for name, arr in batch.items():
            results.setdefault(name, []).append(arr)
    return {k: np.concatenate(v) for k, v in results.items()}


def analyze():
    config = load(RESULT/"freeze.json")
    with np.load(RESULT/"predictions.npz", allow_pickle=False) as src:
        data = dict(src)
    traces = branch_data(data, config)
    ys, yb, ts, tb = data["outcomes"].T
    target = config["budget_fraction"]*5*average(tb)
    larger = config["native_secondary_fraction"]*5*average(tb)
    systems, points = summarize_traces(traces, config, target, larger)
    sampled = resample(traces, data, config)
    accuracies = {}
    for k, arr in sampled.items():
        accuracies[k] = dict(accuracy=float(arr[0]), ci95=interval(arr[1:]))
        if k in points and abs(float(arr[0])-points[k].mean()) > 1e-5:
            raise ValueError(f"Unresampled calculation differs for {k}")
    comparisons = []
    for a, b in (*PRIMARY, *SECONDARY):
        diff = sampled[a]-sampled[b]
        v = diff[1:]
        p = min(1., 2*(1+min(np.count_nonzero(v<=0), np.count_nonzero(v>=0)))/(len(v)+1))
        comparisons.append(dict(first=a, second=b, difference=float(diff[0]), ci95=interval(v),
                                bootstrap_p=p, primary=(a,b) in PRIMARY))
    adjusted = holm([r["bootstrap_p"] for r in comparisons if r["primary"]])
    for row, p in zip(comparisons[:len(PRIMARY)], adjusted, strict=True):
        row["holm_p"] = p
    native = average(data["native"])
    old_y, old_t = data["old_small"].T
    workers = dict(oracle=oracle(ys, yb, ts, 5*tb, target),
                   small=dict(accuracy=float(average(ys)), cost=float(average(ts))),
                   large=dict(accuracy=float(average(yb)), cost=float(5*average(tb))),
                   native=dict(accuracy=float(native[0]), cost=float(native[1]), handoff=float(native[2]),
                               at_start=float(native[3])),
                   eligible=float(average(ts>PREFIX)), pairs=dict(
                       rescue=int(((ys==0)&(yb==1)).sum()), harm=int(((ys==1)&(yb==0)).sum())),
                   old_small=dict(accuracy=float(average(old_y)), cost=float(average(old_t)),
                                  agreement=float(average(old_y==ys)), exact_length=float(average(old_t==ts))))
    result = dict(n=len(ys), target=target, secondary_target=larger, workers=workers, systems=systems,
                  trained_operating_points=trained_operating_points(data),
                  accuracies=accuracies, comparisons=comparisons)
    save(RESULT/"estimates.json", result)
    with (RESULT/"comparisons.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["first","second","difference_pp","ci95_low_pp","ci95_high_pp","bootstrap_p","holm_p","primary"])
        for r in comparisons:
            writer.writerow([r["first"],r["second"],100*r["difference"],*[100*x for x in r["ci95"]],
                             r["bootstrap_p"], r.get("holm_p",""),r["primary"]])
    return result


if __name__ == "__main__":
    analyze()
