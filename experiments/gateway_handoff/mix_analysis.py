"""Freeze development cutoffs and compare worker-state routing on paired evaluations."""
import argparse
import subprocess

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from analyze import holm
from data import PREFIX, ROOT, load, questions, save
from environment import outcomes
from mix_native import RESULT
from mix_train import ACTORS, RECIPES, asset, digest
from operating import FRACTION, RATES, at_budget, bracket, cuts, frontier, interpolate, random_at, thresholds
from train import SEEDS, checkpoint

SYSTEMS = {}
for recipe in RECIPES:
    for timing in ("gateway", "handoff", "combined"):
        SYSTEMS[f"{recipe}_{timing}"] = (recipe + "_entry", recipe + "_trajectory", timing)
for kind in ("prompt", "last"):
    for timing in ("handoff", "combined"):
        SYSTEMS[f"enriched_{timing}_{kind}"] = ("enriched_entry", "enriched_" + kind, timing)
for timing in ("gateway", "handoff", "combined"):
    SYSTEMS["prior_" + timing] = ("prior_entry", "prior_trajectory", timing)
SYSTEMS["enriched_entry_prior_late"] = ("enriched_entry", "prior_trajectory", "combined")
SYSTEMS["enriched_adaptive"] = ("enriched_entry", "enriched_trajectory", "adaptive")
PRIMARY = [("enriched_combined", "expanded_combined"), ("expanded_combined", "historical_combined"),
           ("enriched_combined", "enriched_combined_prompt"), ("enriched_combined", "enriched_gateway")]
SECONDARY = [("enriched_combined", "enriched_combined_last"), ("enriched_combined_last", "enriched_combined_prompt"),
             ("enriched_handoff", "enriched_handoff_prompt"), ("enriched_handoff", "enriched_handoff_last"),
             ("enriched_combined", "enriched_handoff"), ("corrected_combined", "expanded_combined"),
             ("enriched_combined", "corrected_combined"), ("enriched_combined", "prior_combined"),
             ("enriched_combined", "enriched_entry_prior_late"), ("enriched_gateway", "prior_gateway"),
             ("enriched_handoff", "prior_handoff"), ("enriched_gateway", "expanded_gateway"),
             ("enriched_handoff", "expanded_handoff"), ("expanded_gateway", "historical_gateway"),
             ("enriched_gateway", "random"), ("enriched_combined", "random"), ("prior_gateway", "random"),
             ("enriched_adaptive", "enriched_gateway"), ("enriched_adaptive", "enriched_combined"),
             ("historical_enriched_combined", "historical_combined"), ("enriched_combined", "historical_enriched_combined")]


def scores(data, system, i):
    entry, late, _ = SYSTEMS[system]
    return np.column_stack([data[k] if data[k].ndim == 1 else data[k][i] for k in (entry, late)])


def cutoff(z, values, timing, early_rate=0.2):
    if timing != "combined":
        return thresholds(z, values, timing)
    early = cuts(z[:, 0], [early_rate])[0]
    reached = (z[:, 0] <= early) & (values[:, 2] > PREFIX)
    return np.stack([np.full(len(RATES), early), cuts(z[reached, 1], RATES)])


def freeze():
    if (RESULT / "freeze.json").exists():
        raise FileExistsError("The diversity operating points are already frozen")
    training, actors = {}, {}
    for recipe, kind in ACTORS:
        name = f"{recipe}_{kind}"
        actors[name], training[name] = {}, {}
        for seed in SEEDS:
            path = asset(seed, recipe, kind)
            report = load(path.with_suffix(".json.gz"))
            actors[name][seed] = digest(path)
            if report["checkpoint_sha256"] != actors[name][seed]:
                raise ValueError("The fitted weights differ from their training record")
            training[name][seed] = report
    for seed in SEEDS:
        for k in ("entry", "trajectory"):
            assert training["enriched_" + k][seed]["ids"] == training["corrected_" + k][seed]["ids"]
        assert training["enriched_prompt"][seed]["ids"] == training["enriched_trajectory"][seed]["ids"]
        assert training["enriched_last"][seed]["ids"] == training["enriched_trajectory"][seed]["ids"]
    save(RESULT / "training.json.gz", training)
    calibration = {}
    for split in ("mixdev", "dev"):
        with np.load(RESULT / f"scores-{split}.npz") as src:
            data = dict(src)
        values = data["outcomes"]
        target = FRACTION * 5 * values[:, 3].mean(dtype=float)
        calibration[split] = {}
        for name, (_, _, timing) in SYSTEMS.items():
            choices = [("gateway", 0.), ("handoff", 0.), ("combined", 0.1), ("combined", 0.2), ("combined", 0.3)] if timing == "adaptive" else [(timing, 0.2)]
            candidates = []
            for mode, rate in choices:
                points = []
                for i in range(len(SEEDS)):
                    z = scores(data, name, i)
                    cut = cutoff(z, values, mode, rate)
                    if timing == "adaptive":
                        cut[:, 0], cut[:, -1] = [1e6, 1e6], [-1e6, 1e6]
                    acc, c = frontier(z, values, cut)
                    costs = c.mean(0, dtype=float)
                    points.append(dict(cut=cut.tolist(), deployment=int(np.argmin(abs(costs - target))),
                        mode=mode, early_rate=rate if mode == "combined" else None,
                        dev_accuracy=float(at_budget(acc.mean(0, dtype=float), costs, target))))
                candidates.append(points)
            calibration[split][name] = max(candidates, key=lambda ps: np.mean([p["dev_accuracy"] for p in ps]))
    save(RESULT / "freeze.json", dict(actors=actors, calibration=calibration, seeds=SEEDS, primary=PRIMARY,
         warm_actors={seed: digest(checkpoint(seed, "warm", 0)) for seed in SEEDS},
         prior_sha256=digest(RESULT / "native-priors.npz"), questions_sha256=digest(RESULT / "questions.json.gz"),
         probe_sha256=digest(RESULT / "worker-state-probes.npz"),
         development_sha256={s: digest(RESULT / f"scores-{s}.npz") for s in calibration}))


def summarize(split):
    path = RESULT / "freeze.json"
    if path.read_bytes() != subprocess.check_output(["git", "show", "HEAD:" + str(path.relative_to(ROOT))], cwd=ROOT):
        raise ValueError("Commit the operating points before held-out evaluation")
    lock = load(path)
    with np.load(RESULT / f"scores-{split}.npz") as src:
        data = dict(src)
    v = data["outcomes"].astype(float)
    ys, yb, ts, tb = v.T
    n = len(v)
    target = FRACTION * 5 * tb.mean()
    blind_rate = (target - ts.mean()) / ((5 * tb).mean() - ts.mean())
    blind = float(random_at(ys.mean(), yb.mean(), ts.mean(), 5 * tb.mean(), target))
    names = list(SYSTEMS)
    cells = (2 * ys + yb).astype(int)
    rows = questions(split)
    np.testing.assert_array_equal(data["ids"], [r["id"] for r in rows])
    groups = np.array([r.get("source", r.get("level") or r["dataset"]) for r in rows])
    by_source = {g: dict(n=int((groups == g).sum()), small=ys[groups == g].mean(), large=yb[groups == g].mean(),
                         cells=np.bincount(cells[groups == g], minlength=4).tolist(), accuracy={})
                 for g in sorted(set(groups))}
    grid = np.empty((n, len(names), len(SEEDS), 2, len(RATES)), dtype=np.float32)
    systems = {"random": dict(accuracy=blind, cost=target, early=blind_rate, late=0.)}
    calibration = lock["calibration"]["mixdev" if split == "mixtest" else "dev"]
    for j, name in enumerate(names):
        seeds = []
        case_accuracy = np.zeros(n)
        case_switch = np.zeros(n)
        for i, cfg in enumerate(calibration[name]):
            z = scores(data, name, i)
            cut = np.array(cfg["cut"])
            curve = frontier(z, v, cut, details=True)
            grid[:, j, i, 0] = curve["accuracy"]
            grid[:, j, i, 1] = curve["cost"]
            means = {k: a.mean(0, dtype=float) for k, a in curve.items()}
            low, alpha = bracket(means["cost"], target)
            matched = {k: float(interpolate(a, low, alpha)) for k, a in means.items()}
            case_accuracy += ((1 - alpha) * curve["accuracy"][:, low] + alpha * curve["accuracy"][:, low + 1]) / len(SEEDS)
            for timing in ("early", "late"):
                event = (1 - alpha) * curve[timing][:, low] + alpha * curve[timing][:, low + 1]
                case_switch += event / len(SEEDS)
                matched[timing + "_rescue"] = np.mean(event * (cells == 1))
                matched[timing + "_harm"] = np.mean(event * (cells == 2))
            matched["deployment_accuracy"] = means["accuracy"][cfg["deployment"]]
            matched["deployment_cost"] = means["cost"][cfg["deployment"]]
            mode = cfg["mode"]
            p = expit(z[:, 0].astype(float)) if mode != "handoff" else np.zeros(n)
            q = expit(z[:, 1].astype(float)) if mode != "gateway" else np.zeros(n)
            raw_accuracy, raw_cost, raw_late = outcomes(p, q, ts > PREFIX, ys, yb, ts, tb)
            matched.update(raw_accuracy=raw_accuracy.mean(), raw_cost=raw_cost.mean(),
                           raw_early=p.mean(), raw_late=raw_late.mean())
            risk = (ys != yb) if mode == "gateway" else ((ys != yb) & (ts > PREFIX) & (z[:, 0] <= cut[0, low]))
            if len(np.unique(yb[risk])) == 2:
                matched["disagreement_auc"] = roc_auc_score(yb[risk], z[risk, int(mode != "gateway")])
            seeds.append(matched)
        systems[name] = {k: float(np.mean([r[k] for r in seeds])) for k in seeds[0] if all(k in r for r in seeds)}
        systems[name]["seed_accuracy"] = [r["accuracy"] for r in seeds]
        systems[name]["switch_by_cell"] = [float(case_switch[cells == k].mean()) if np.any(cells == k) else None for k in range(4)]
        for group, row in by_source.items():
            row["accuracy"][name] = case_accuracy[groups == group].mean()
        s = systems[name]
        np.testing.assert_allclose(s["accuracy"], ys.mean() + s["rescue"] - s["harm"], atol=1e-10)
        np.testing.assert_allclose(s["cost"], target, atol=1e-7)
    matrix = grid.reshape(n, -1)
    rng = np.random.default_rng({"mixtest": 75112, "reserve": 75113, "test": 75114, "transfer": 75115}[split])
    samples = []
    for start in range(0, 5000, 64):
        batch = min(64, 5000 - start)
        counts = rng.multinomial(n, np.full(n, 1/n), batch).astype(np.float32)
        seed_weight = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1/len(SEEDS)), batch) / len(SEEDS)
        s, b, cs, cb = (counts @ np.column_stack([ys, yb, ts, 5*tb]) / n).T
        budget = FRACTION * cb
        means = (counts @ matrix).astype(float).reshape(batch, len(names), len(SEEDS), 2, len(RATES)) / n
        matched = at_budget(means[:, :, :, 0], means[:, :, :, 1], budget[:, None, None])
        values = (matched * seed_weight[:, None, :]).sum(-1)
        samples.append(np.column_stack([values, random_at(s, b, cs, cb, budget)]))
    samples = np.concatenate(samples)
    index = names + ["random"]
    comparisons = []
    for first, second in PRIMARY + SECONDARY:
        diff = samples[:, index.index(first)] - samples[:, index.index(second)]
        p = min(1., 2 * (1 + min((diff <= 0).sum(), (diff >= 0).sum())) / (len(diff) + 1))
        comparisons.append(dict(first=first, second=second, estimate=systems[first]["accuracy"]-systems[second]["accuracy"],
                                ci95=np.percentile(diff, [2.5, 97.5]).tolist(), bootstrap_p=p))
    if split == "mixtest":
        for row, adjusted in zip(comparisons[:len(PRIMARY)], holm([r["bootstrap_p"] for r in comparisons[:len(PRIMARY)]])):
            row["holm_p"] = adjusted
    for j, k in enumerate(index):
        systems[k]["ci95"] = np.percentile(samples[:, j], [2.5, 97.5]).tolist()
    factorial = ["enriched_combined", "expanded_combined", "historical_enriched_combined", "historical_combined"]
    signs = np.array([1, -1, -1, 1])
    interaction = dict(estimate=float(np.array([systems[k]["accuracy"] for k in factorial]) @ signs),
                       ci95=np.percentile(samples[:, [index.index(k) for k in factorial]] @ signs, [2.5, 97.5]).tolist())
    save(RESULT / f"results-{split}.json", dict(n=n, budget=target, small=ys.mean(), large=yb.mean(),
         small_cost=ts.mean(), large_cost=5*tb.mean(), cells=np.bincount(cells, minlength=4).tolist(),
         by_source=by_source, systems=systems, comparisons=comparisons, factorial_interaction=interaction,
         scores_sha256=digest(RESULT / f"scores-{split}.npz")))
    print(f"{split}: {n} questions at {target:.2f} units", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "evaluate"])
    parser.add_argument("--splits", nargs="+", choices=["mixtest", "reserve", "test", "transfer"],
                        default=["mixtest","reserve","test","transfer"])
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze()
    else:
        for part in args.splits:
            summarize(part)
