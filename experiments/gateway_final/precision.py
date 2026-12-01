"""Estimate confirmation precision from development outcomes and two paired pilot launches."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from protocol import ART, SEED, load, save, sha
from common import read_jsonl, split_file
from policies import decide, outcome, read_scored
from score_branches import arrays


def paired_metrics(rows, model, rule):
    y, cost = outcome(rows, model["family"], decide(model, rows, rule))
    y7, cost7 = arrays(rows, "direct7")
    return np.column_stack((y - y7, cost - .8 * cost7))


def simulate(freeze, pilot, repeat, counts, blocks):
    registry = load(freeze / "freeze.json")
    primary = registry["primary"]
    family, rule = primary["family"], primary["rule"]
    model_path = freeze / f"{family}.joblib"
    if sha(model_path) != registry["models_sha256"][family]:
        raise ValueError("Frozen model changed")
    model = joblib.load(model_path)
    paths = [ART / path for path in registry["dev"]]
    if any(sha(path / "scored.json.gz") != registry["dev"][str(path.relative_to(ART))] for path in paths):
        raise ValueError("Development bank differs from the freeze")
    dev = read_scored(paths, "dev")
    differences = paired_metrics(dev, model, rule)
    grouped = defaultdict(list)
    for row, measurement in zip(dev, differences, strict=True):
        grouped[row["subject"], row["level"]].append(measurement)
    strata = Counter((r["subject"], r["level"]) for r in read_jsonl(split_file("math", "test")))
    population = strata.total()
    if min(counts) < 1 or max(counts) > population or min(blocks) < 1:
        raise ValueError("Invalid counts or number of blocks")
    pooled = np.cov(differences.T)
    question_cov = np.zeros((2, 2))
    fallback = []
    for key, size in strata.items():
        cell = grouped[key]
        if len(cell) < 2:
            fallback.append(list(key))
        covariance = np.cov(np.asarray(cell).T) if len(cell) >= 2 else pooled
        question_cov += size / population * covariance
    runs = [read_scored([path], "train") for path in (pilot, repeat)]
    manifests = [load(path / "manifest.json") for path in (pilot, repeat)]
    if manifests[0]["settings"]["block"] == manifests[1]["settings"]["block"] or manifests[0]["app_id"] == manifests[1]["app_id"]:
        raise ValueError("Pilot inputs must come from independent launches")
    if [r["id"] for r in runs[0]] != [r["id"] for r in runs[1]]:
        raise ValueError("Pilot runs must cover identical IDs in registered order")
    launch_means = [paired_metrics(rows, model, rule).mean(axis=0) for rows in runs]
    launch_cov = np.cov(np.asarray(launch_means).T)
    normal = np.random.default_rng(SEED).normal(size=(20000, 2))
    mean7 = float(arrays(dev, "direct7")[1].mean())
    gaps = sorted({0., -.01, float(differences[:, 0].mean())})
    results = []
    for n in counts:
        for k in blocks:
            for multiplier in (0., 1., 2.):
                covariance = question_cov / n + multiplier**2 * launch_cov / k
                values, vectors = np.linalg.eigh(covariance)
                noise = (normal * np.sqrt(np.maximum(values, 0))) @ vectors.T
                margin = 1.96 * np.sqrt(np.diag(covariance))
                for gap in gaps:
                    for cost_ratio in sorted({.75, .80, registry["cost_ratio"]}):
                        passes = ((gap + noise[:, 0] - margin[0] > -.02) &
                                  ((cost_ratio - .8) * mean7 + noise[:, 1] + margin[1] <= 0))
                        results.append({"n": n, "blocks": k, "launch_sd_multiplier": multiplier,
                                        "true_gap": gap, "true_cost_ratio": cost_ratio,
                                        "joint_pass_probability": float(passes.mean()),
                                        "accuracy_half_width": float(margin[0]), "cost_half_width": float(margin[1])})
    return {"freeze_sha256": sha(freeze / "freeze.json"), "pilot_app_ids": [m["app_id"] for m in manifests],
            "simulations": len(normal), "seed": SEED, "mean_7b_dev_cost": mean7,
            "test_population": population, "fallback_covariance_strata": fallback,
            "question_covariance": question_cov.tolist(), "pilot_launch_covariance": launch_cov.tolist(),
            "method": "Stratified normal approximation with paired quality and cost. Two pilot launches estimate block variation. No finite-population correction.",
            "scenarios": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs="+", required=True)
    parser.add_argument("--blocks", type=int, nargs="+", default=[1, 3, 5])
    args = parser.parse_args()
    save(args.freeze / "precision.json", simulate(args.freeze, args.pilot, args.repeat, args.counts, args.blocks))
