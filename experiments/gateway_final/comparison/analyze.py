"""Rebuild the project comparison from pinned Git objects and the frozen gateway runs."""

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
# Gateway analysis modules use the original experiment directory as their import root.
# ruff: noqa: E402
sys.path.insert(0, str(HERE.parent))
from protocol import ART, ROOT, SEED, load, sha
from common import read_jsonl, split_file
from policies import decide, read_scored
from report import read_block
from score_branches import stratified_draws

GATEWAY = "1adec5e2c1d52638d23286bf879432686cd7aea6"
COOP = "b7dd654fd4b1b6f52b189d3e42f3c640411aee16"
HANDOFF = "51899fa88acc2750c360107f577428d4990ae9f9"
FULL = "experiments/rl_cooperation/results/full/"
HIST = "handoff-rl/tables/"
FREEZE = ART / "freeze-v1"
B = 2000
sources = {}


def source(ref, path):
    data = subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT)
    sources[f"{ref}:{path}"] = hashlib.sha256(data).hexdigest()
    return data


def records(ref, path):
    return list(csv.DictReader(io.StringIO(source(ref, path).decode())))


def summary(point, draws):
    return {"mean": float(point), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def allocation(outcomes, selected, rows):
    """Direct-worker gains by frozen choice. Inputs have axes launch, question, worker."""
    diff = 100 * (outcomes[:, :, 0] - outcomes[:, :, 1])  # direct 7B minus direct 3B
    run_draws = np.random.default_rng(SEED).integers(len(diff), size=(B, len(diff)))
    id_draws = stratified_draws(rows, B, SEED + 1)
    means = [diff[:, selected].mean(), diff[:, ~selected].mean()]
    samples = []
    for launches, ids in zip(run_draws, id_draws, strict=True):
        values = diff[launches][:, ids].mean(axis=0)
        routed = selected[ids]
        samples.append([values[routed].mean(), values[~routed].mean()])
    draws = np.asarray(samples)
    return {
        "n": len(rows),
        "n_to_7b": int(selected.sum()),
        "launches": len(diff),
        "gain_to_7b_pp": summary(means[0], draws[:, 0]),
        "gain_to_3b_pp": summary(means[1], draws[:, 1]),
        "gain_difference_pp": summary(means[0] - means[1], draws[:, 0] - draws[:, 1]),
    }


def gateway():
    reg, design, final = (
        load(FREEZE / filename) for filename in ["freeze.json", "test-design.json", "final-results.json"]
    )
    for name in ("freeze.json", "test-design.json", "final-results.json", "dev-grid.json"):
        path = FREEZE / name
        assert source(GATEWAY, str(path.relative_to(ROOT))) == path.read_bytes()
    assert sha(split_file("math", "test")) == design["source_sha256"]
    assert sha(FREEZE / "freeze.json") == design["freeze_sha256"] == final["registry_sha256"]
    assert sha(FREEZE / "test-design.json") == final["design_sha256"]
    for family, fingerprint in reg["models_sha256"].items():
        assert sha(FREEZE / f"{family}.joblib") == fingerprint
    models = {f: joblib.load(FREEZE / f"{f}.joblib") for f in reg["models_sha256"]}
    paths = [ART / p for p in reg["dev"]]
    for path, fingerprint in zip(paths, reg["dev"].values(), strict=True):
        assert sha(path / "scored.json.gz") == fingerprint
    dev = read_scored(paths, "dev")
    y = np.array([[r["arms"][arm]["y"] for arm in ("direct7", "direct3")] for r in dev])
    dev_choice = decide(models["A"], dev, reg["primary"]["rule"])
    assert reg["primary"]["family"] == "A"
    test = {r["id"]: r for r in read_jsonl(split_file("math", "test"))}
    rows = [test[i] for i in design["ids"]]
    choice = decide(models["A"], rows, reg["primary"]["rule"])
    raw = []
    for b in range(design["blocks"]):
        block_dir = FREEZE / "test-runs" / f"b{b:02d}"
        (manifest,) = block_dir.glob("*/manifest.json")
        assert source(GATEWAY, str(manifest.relative_to(ROOT))) == manifest.read_bytes()
        decisions = {
            i: row["A"] for p in sorted(block_dir.glob("*/decisions-*.json.gz")) for i, row in load(p).items()
        }
        assert set(decisions) == set(design["ids"]) and np.array_equal(
            [decisions[i] for i in design["ids"]], choice
        )
        block, _, _ = read_block(FREEZE, b, design, reg, test, models)
        raw.append(block)
    raw = np.stack(raw)
    assert np.allclose(
        raw.mean(axis=(0, 1)),
        [
            [final["estimates"][f"{key}_{m}"]["mean"] for m in ("accuracy", "cost")]
            for key in ("gateway", "7b", "3b")
        ],
    )
    screen_path = ART / "dev-screen.json"
    screen = json.loads(source(GATEWAY, str(screen_path.relative_to(ROOT))))
    return {
        "confirmed": final["estimates"],
        "by_launch": final["per_block"],
        "blind": final["primary_minus_matched_blind"],
        "audit": final["audit_contrasts"],
        "branch_counts": final["eligible_counts_across_launches"],
        "dev_allocation": allocation(y[None, :, :], dev_choice, dev),
        "test_allocation": allocation(raw[:, :, 1:, 0], choice, rows),
        "dev_points": load(FREEZE / "dev-grid.json"),
        "selected": reg["primary"],
        "dev_cost_ratio": reg["cost_ratio"],
        "dev_screen": screen,
    }


def shared_prefixes():
    bank = load(ART / "runs/dev-b00/0000-0100/scored.json.gz")
    dev = {r["id"]: r for r in bank if r["eligible"]}
    # Verify question identity as well as the nominal IDs in the two development splits.
    rel = "data/splits/math_dev.jsonl"
    assert source(COOP, rel) == (ROOT / rel).read_bytes()
    all_e3 = records(COOP, FULL + "e3_prefixes.csv")
    e3 = {r["id"]: r for r in all_e3 if int(r["cut"]) == 256}
    assert len(e3) == sum(int(r["cut"]) == 256 for r in all_e3)
    paired = []
    for i in sorted(dev.keys() & e3.keys()):
        r = dev[i]["arms"]
        e = e3[i]
        paired.append(
            {
                "id": i,
                "e3_prefix_tokens": int(e["partial_tokens"]),
                "gateway_prefix_tokens": 256,
                "e3_restart": int(float(e["restart_correct"])),
                "e3_continue": int(float(e["continue_correct"])),
                "gateway_restart": r["restart"]["y"],
                "gateway_continue": r["switch"]["y"],
            }
        )
    with (HERE / "matched-prefixes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=paired[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(paired)
    delta = (
        np.array([[r[g + "_restart"] - r[g + "_continue"] for g in ("e3", "gateway")] for r in paired]) * 100
    )
    ix = np.random.default_rng(SEED).integers(len(delta), size=(B, len(delta)))
    boot = delta[ix].mean(axis=1)
    out = {
        "n_shared": len(paired),
        "n_gateway_eligible": len(dev),
        "n_e3_at_256": len(e3),
        "e3_restart_minus_continue_pp": summary(delta[:, 0].mean(), boot[:, 0]),
        "gateway_restart_minus_continue_pp": summary(delta[:, 1].mean(), boot[:, 1]),
        "gateway_minus_e3_effect_pp": summary((delta[:, 1] - delta[:, 0]).mean(), boot[:, 1] - boot[:, 0]),
    }
    curves = []
    for correct in ("False", "True"):
        for cut in (128, 256, 512):
            cell = [r for r in all_e3 if r["small_correct"] == correct and int(r["cut"]) == cut]
            curves.append(
                {
                    "small_correct": correct == "True",
                    "cut": cut,
                    "n": len(cell),
                    **{
                        m: 100 * np.mean([float(r[m + "_correct"]) for r in cell])
                        for m in ("continue", "restart", "draft")
                    },
                }
            )
    return out, curves


def research_results():
    gw = gateway()
    overlap, curves = shared_prefixes()
    rel = "data/splits/math_test.jsonl"
    assert (
        source(COOP, rel)
        == source(HANDOFF, "handoff-rl/data/splits_week5/math_test.jsonl")
        == (ROOT / rel).read_bytes()
    )
    seeds = [r for r in records(HANDOFF, HIST + "final6_seeds.csv") if r["dataset"] == "math"]
    intervals = {}
    for name, group in [("all", seeds), ("new", [r for r in seeds if "original" not in r["seed"]])]:
        x = np.array([float(r["excess"]) for r in group])
        half = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        intervals[name] = {"mean": x.mean(), "ci95": [x.mean() - half, x.mean() + half], "n": len(x)}
    external = {
        name: json.loads(source(COOP, FULL + name + ".json"))
        for name in ("e1_tests", "e1_exploratory", "e3_tests", "wave1_tests", "probe_tests", "partner_tests")
    }
    s4 = records(HANDOFF, HIST + "final4_test_secondary.csv")
    return {
        "gateway": gw,
        "shared_prefixes": overlap,
        "e3_curves": curves,
        "cooperation": external,
        "hard_cap": records(COOP, "tables/w5_s2_budget_curve.csv"),
        "cap_effect": records(COOP, "tables/w5_s1_budget_effect.csv"),
        "early_routers": records(GATEWAY, "tables/w4_curve_gap_ci.csv"),
        "baselines": records(GATEWAY, "tables/w5_baselines.csv"),
        "handoff_operating_points": records(HANDOFF, HIST + "final4_test_main.csv"),
        "small_probe": [
            r
            for r in records(COOP, FULL + "probe_auroc.csv")
            if r["selected"] == "True" and r["point"] in ("0", "end")
        ],
        "replicate_drift": records(COOP, "tables/w5_s2_replicate_drift.csv"),
        "handoff_seeds": seeds,
        "across_seeds_pp": intervals,
        "handoff_same_rate": records(HANDOFF, HIST + "final4_test_primary.csv"),
        "handoff_cost_matched": [r for r in s4 if "COST-matched" in r["vs"]],
        "e1_operating_points": [
            r
            for r in records(COOP, FULL + "e1_summary.csv")
            if r["split"] == "test" and float(r["lambda"]) == 0.3
        ],
        "e1_at_start_seeds": [
            r
            for r in records(COOP, FULL + "e1_seeds.csv")
            if r["split"] == "test" and r["policy"] == "A2" and float(r["lambda"]) == 0.3
        ],
        "gateway_commit": GATEWAY,
        "bootstrap": {"draws": B, "seed": SEED, "allocation_question_seed": SEED + 1},
        "external_blob_sha256": sources,
    }


if __name__ == "__main__":
    result = research_results()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result["gateway"][k] for k in ("dev_allocation", "test_allocation")}, indent=2))
    print(result["shared_prefixes"], result["across_seeds_pp"])
