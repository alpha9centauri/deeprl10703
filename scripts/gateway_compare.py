"""Week 5: matched comparisons across gateway runs, with blind mixture controls.

Each run directory is one condition. Conditions on the same dataset must cover the
same question IDs, which run_gateway.py's --ids-file gives them, and a mismatch is
refused rather than quietly intersected.

    python scripts/gateway_compare.py runs/s1-gsm8k-* runs/s1-math-*

Paired bootstrap throughout, the same methodology as bootstrap_ci.py: B resamples
drawn from one shared index matrix per dataset, so every difference is paired on
the same questions and the shared question-difficulty variance cancels.

Blind mixtures need no extra generation. A blind policy picks its worker without
seeing the question, so its expected per-question correctness is the weighted mean
of the standalone outcomes and its cost the weighted mean of theirs. Registered on
the 0.25 simplex before any of it is looked at, this is the control for what model
mixing buys with no decision model at all.
"""
import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TABLES, read_jsonl

# matching bootstrap_ci.py, so Week 5 intervals are built the way Week 4's were
B = 10000
BOOT_SEED = 20261116
ALPHA = 0.05
DELTA = 1.0                    # accuracy points the power column resolves
N_COEF = 7.849                 # (z_0.975 + z_0.80) ** 2
STEPS = (0.0, 0.25, 0.5, 0.75, 1.0)


def load_condition(directory):
    """One condition's per-question correctness and cost, aligned on sorted id."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if not (directory / "scored.jsonl").exists():
        raise SystemExit(f"{directory}: no scored.jsonl. Run\n"
                         f"  python scripts/gateway_summary.py {directory} "
                         f"--score-input <the split it ran on>")
    rows = sorted(read_jsonl(directory / "scored.jsonl"), key=lambda r: r["id"])
    events = read_jsonl(directory / "events.jsonl")
    cfg = manifest["config"]
    # gateway_summary.py wrote this alongside scored.jsonl; the controller timing and
    # memory the report needs are measured there, not recoverable from the rows
    summary = json.loads((directory / "summary.json").read_text())

    first = {}
    for e in events:
        if e["event"] == "segment" and e["id"] not in first:
            first[e["id"]] = e["worker"]
    switched = Counter(f"{e['prior_worker']}->{e['worker']}" for e in events
                       if e["event"] == "segment" and e["prior_worker"]
                       and e["prior_worker"] != e["worker"] and not e["validation_error"])

    return {
        "name": directory.name,
        "dataset": rows[0].get("dataset"),
        "mode": cfg["mode"],
        "standalone": cfg["fixed_worker"] if cfg["mode"] == "fixed" else None,
        "budget": cfg["budget"],
        "router": manifest.get("router"),
        "cost_scope": manifest["cost_scope"],
        "ids": [r["id"] for r in rows],
        "correct": np.array([bool(r["correct"]) for r in rows], float),
        "cost": np.array([r["worker_cost"] for r in rows], float),
        "switches": np.array([r["switches"] for r in rows], float),
        "eos": np.array([r["stop_reason"] == "eos" for r in rows], float),
        "tokens": {w: sum(r["tokens_by_worker"].get(w, 0) for r in rows)
                   for w in cfg["workers"]},
        "first_workers": Counter(first.get(r["id"]) for r in rows),
        "transitions": switched,
        "cost_is_lower_bound": any(not r["accounting_complete"] for r in rows),
        "router_p50_s": summary["router_p50_wall_s"],
        "router_p95_s": summary["router_p95_wall_s"],
        "fallback_rate": summary["fallback_rate"],
        "capped_rate": summary["capped_rate"],
        "peak_memory_bytes": (summary["memory"] or {}).get("peak_used_bytes"),
        "run_wall_s": summary["wall_s"],
        "timing_scope": summary["timing_scope"],
    }


def policies(workers):
    """Registered blind policies: the 0.25 simplex over the standalone workers."""
    if len(workers) == 1:
        return [{workers[0]: 1.0}]
    if len(workers) == 2:
        a, b = workers
        return [{a: p, b: round(1 - p, 2)} for p in STEPS]
    a, b, c = workers
    return [{a: i / 4, b: j / 4, c: (4 - i - j) / 4}
            for i in range(5) for j in range(5 - i)]


def blind(weights, standalone, field):
    """Expected per-question value of a blind policy, from standalone outcomes."""
    return sum(p * standalone[w][field] for w, p in weights.items() if p)


def label(weights):
    return " ".join(f"{w}={p:g}" for w, p in weights.items() if p)


def interval(draws):
    lo, hi = np.percentile(draws, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(lo), float(hi)


def envelope(scored):
    """The blind frontier as (cost, index) pairs: what is actually buyable at a cost.

    Several registered policies can land on the same cost, so the strongest at each
    cost wins; and a policy that costs more while scoring less is dominated, because
    the cheaper one is always available instead. Dropping those keeps the frontier
    non-decreasing. Both rules push the reference up, which is the direction that
    cannot flatter the router.
    """
    best = {}
    for i, acc, cost in scored:
        key = round(cost, 6)
        if key not in best or acc > best[key][1]:
            best[key] = (i, acc)
    out, ceiling = [], float("-inf")
    for cost, (i, acc) in sorted(best.items()):
        if acc > ceiling:
            out.append((cost, i))
            ceiling = acc
    return out


def bracket(target, curve):
    """Indices of the envelope policies that straddle target, or None if outside it.

    Chosen once from the observed costs rather than per resample, so the reference
    stays two predeclared policies instead of drifting between replicates.
    """
    if target < curve[0][0] or target > curve[-1][0]:
        return None
    for (c_lo, i), (c_hi, j) in zip(curve, curve[1:]):
        if c_lo <= target <= c_hi:
            return i, j
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", type=Path, nargs="+")
    ap.add_argument("--tag", default="w5", help="prefix for the written tables")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args()

    conditions = [load_condition(d) for d in args.run_dirs]
    by_dataset = {}
    for c in conditions:
        by_dataset.setdefault(c["dataset"], []).append(c)

    ci_rows, pair_rows, power_rows, mix_rows, ref_rows, route_rows = [], [], [], [], [], []

    for ds, conds in sorted(by_dataset.items()):
        ids = conds[0]["ids"]
        for c in conds[1:]:
            if c["ids"] != ids:
                extra, missing = set(c["ids"]) - set(ids), set(ids) - set(c["ids"])
                raise SystemExit(
                    f"{ds}: {c['name']} and {conds[0]['name']} are not the same "
                    f"questions ({len(missing)} missing, {len(extra)} extra). Matched "
                    f"comparisons need one shared ids.json; pass --ids-file when running.")
        n = len(ids)
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n, size=(B, n))      # shared, so the diffs are paired
        print(f"\n{ds}: {n} questions, {len(conds)} conditions, B={B}, "
              f"one question = {100.0 / n:.3f} points")

        boot = {c["name"]: 100.0 * c["correct"][idx].mean(axis=1) for c in conds}
        for c in conds:
            lo, hi = interval(boot[c["name"]])
            ci_rows.append({
                "dataset": ds, "condition": c["name"], "mode": c["mode"],
                "standalone_worker": c["standalone"], "router": c["router"],
                "accuracy": round(100.0 * c["correct"].mean(), 2),
                "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                "ci_halfwidth": round((hi - lo) / 2, 2),
                "budget_cap_per_question": c["budget"],
                "achieved_mean_cost": round(float(c["cost"].mean()), 1),
                "p95_cost": round(float(np.percentile(c["cost"], 95)), 1),
                "cost_is_lower_bound": c["cost_is_lower_bound"],
                "cost_accounting": c["cost_scope"],
                "eos_rate": round(float(c["eos"].mean()), 4),
                "capped_rate": c["capped_rate"], "fallback_rate": c["fallback_rate"],
                "mean_switches": round(float(c["switches"].mean()), 3),
                "router_p50_s": c["router_p50_s"], "router_p95_s": c["router_p95_s"],
                "peak_memory_bytes": c["peak_memory_bytes"],
                "run_wall_s": c["run_wall_s"], "timing_scope": c["timing_scope"],
                **{f"tokens_{w}": t for w, t in c["tokens"].items()},
                "n": n, "B": B, "boot_seed": BOOT_SEED,
            })
            route_rows.append({
                "dataset": ds, "condition": c["name"], "mode": c["mode"],
                "mean_switches": round(float(c["switches"].mean()), 3),
                "first_workers": json.dumps(dict(c["first_workers"])),
                "transitions": json.dumps(dict(c["transitions"])),
            })

        for a, b in combinations(conds, 2):
            d = boot[a["name"]] - boot[b["name"]]
            lo, hi = interval(d)
            n01 = int(np.sum((a["correct"] == 0) & (b["correct"] == 1)))
            n10 = int(np.sum((a["correct"] == 1) & (b["correct"] == 0)))
            p_d = (n01 + n10) / n
            needed = N_COEF * p_d / (DELTA / 100.0) ** 2
            pair_rows.append({
                "dataset": ds, "condition_a": a["name"], "condition_b": b["name"],
                "acc_a": round(100.0 * a["correct"].mean(), 2),
                "acc_b": round(100.0 * b["correct"].mean(), 2),
                "diff": round(100.0 * (a["correct"].mean() - b["correct"].mean()), 2),
                "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                "significant_at_05": bool(lo > 0 or hi < 0),
                "cost_a": round(float(a["cost"].mean()), 1),
                "cost_b": round(float(b["cost"].mean()), 1),
                "budget_a": a["budget"], "budget_b": b["budget"],
                "n": n, "B": B, "boot_seed": BOOT_SEED,
            })
            power_rows.append({
                "dataset": ds, "condition_a": a["name"], "condition_b": b["name"],
                "n_a_right_b_wrong": n10, "n_a_wrong_b_right": n01,
                "discordant": n01 + n10, "discordance_rate": round(p_d, 4),
                "n_for_80pct_power_at_1_point": int(np.ceil(needed)),
                "current_n": n, "current_n_sufficient": bool(n >= needed),
                "resolvable_at_current_n": round(
                    100.0 * float(np.sqrt(N_COEF * p_d / n)), 2) if p_d else None,
            })

        standalone = {}
        for c in (c for c in conds if c["standalone"]):
            seen = standalone.setdefault(c["standalone"], c)
            if seen is not c:
                # two runs of one worker is a replicate, and quietly keeping either
                # moves the blind control by whatever the drift between them is
                raise SystemExit(
                    f"{ds}: {seen['name']} and {c['name']} are both the "
                    f"{c['standalone']} worker alone. The blind control is built from "
                    "the standalone outcomes, so pass one batch at a time.")
        if len(standalone) < 2:
            print(f"  {ds}: {len(standalone)} standalone condition(s); blind mixtures "
                  f"need at least two, so they are skipped")
            continue

        registered = policies(sorted(standalone, key=lambda w: standalone[w]["cost"].mean()))
        scored = []
        for i, w in enumerate(registered):
            acc = blind(w, standalone, "correct")
            cost = blind(w, standalone, "cost")
            lo, hi = interval(100.0 * acc[idx].mean(axis=1))
            scored.append((i, float(acc.mean()), float(cost.mean())))
            mix_rows.append({
                "dataset": ds, "policy": label(w),
                **{f"p_{k}": round(v, 2) for k, v in w.items()},
                "expected_accuracy": round(100.0 * acc.mean(), 2),
                "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                "expected_cost": round(float(cost.mean()), 1),
                "n": n, "B": B, "boot_seed": BOOT_SEED,
                "note": "analytic reference from standalone outcomes, not a run",
            })

        for c in conds:
            if c["standalone"]:
                continue
            target = float(c["cost"].mean())
            pair = bracket(target, envelope(scored))
            if pair is None:
                ref_rows.append({
                    "dataset": ds, "condition": c["name"],
                    "achieved_mean_cost": round(target, 1), "in_range": False,
                    "reference_accuracy": None, "gap": None,
                    "gap_ci_low": None, "gap_ci_high": None,
                    "note": "achieved cost lies outside the registered blind range; "
                            "an equal-cost comparison is unavailable",
                })
                continue
            w_lo, w_hi = registered[pair[0]], registered[pair[1]]

            def gap(sel):
                a_r = 100.0 * c["correct"][sel].mean(axis=-1)
                c_r = c["cost"][sel].mean(axis=-1)
                a_l = 100.0 * blind(w_lo, standalone, "correct")[sel].mean(axis=-1)
                a_h = 100.0 * blind(w_hi, standalone, "correct")[sel].mean(axis=-1)
                c_l = blind(w_lo, standalone, "cost")[sel].mean(axis=-1)
                c_h = blind(w_hi, standalone, "cost")[sel].mean(axis=-1)
                p = (c_r - c_l) / (c_h - c_l)
                return a_r - (a_l + p * (a_h - a_l))

            observed = float(gap(np.arange(n)))
            lo, hi = interval(gap(idx))
            ref_rows.append({
                "dataset": ds, "condition": c["name"],
                "achieved_mean_cost": round(target, 1), "in_range": True,
                "bracket_low": label(w_lo), "bracket_high": label(w_hi),
                "accuracy": round(100.0 * c["correct"].mean(), 2),
                "reference_accuracy": round(100.0 * c["correct"].mean() - observed, 2),
                "gap": round(observed, 2),
                "gap_ci_low": round(lo, 2), "gap_ci_high": round(hi, 2),
                "beats_blind_at_05": bool(lo > 0),
                "loses_to_blind_at_05": bool(hi < 0),
                "n": n, "B": B, "boot_seed": BOOT_SEED,
                "note": "descriptive analytic reference, not a held-out deployed policy",
            })

    written = []
    for name, rows in (("gateway_ci", ci_rows), ("gateway_pairs", pair_rows),
                       ("gateway_power", power_rows), ("blind_mixtures", mix_rows),
                       ("equal_cost_reference", ref_rows), ("gateway_routing", route_rows)):
        if rows:
            path = args.out_dir / f"{args.tag}_{name}.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            written.append(path)

    for p in written:
        print(f"wrote {p}")

    ci = pd.DataFrame(ci_rows)
    for ds, g in ci.groupby("dataset", sort=True):
        print(f"\n=== {ds}: accuracy with 95% paired bootstrap CI ===")
        for _, r in g.sort_values("achieved_mean_cost").iterrows():
            print(f"  {r.condition:28s} {r.accuracy:6.2f}  "
                  f"[{r.ci_low:6.2f}, {r.ci_high:6.2f}]  +/-{r.ci_halfwidth:4.2f}  "
                  f"cost {r.achieved_mean_cost:7.1f} of {r.budget_cap_per_question}")

    if pair_rows:
        pairs = pd.DataFrame(pair_rows)
        flat = pairs[~pairs.significant_at_05]
        print("\n=== differences that do NOT survive the paired bootstrap ===")
        if flat.empty:
            print("  none")
        for _, r in flat.iterrows():
            print(f"  {r.dataset:8s} {r.condition_a:26s} vs {r.condition_b:26s} "
                  f"{r['diff']:+6.2f}  [{r.ci_low:+6.2f}, {r.ci_high:+6.2f}]")

    if ref_rows:
        print("\n=== gateway conditions against the equal-cost blind reference ===")
        print("    (an analytic reference interpolated between registered blind")
        print("     policies, resampled alongside the condition)")
        for r in ref_rows:
            if not r["in_range"]:
                print(f"  {r['dataset']:8s} {r['condition']:26s} cost "
                      f"{r['achieved_mean_cost']:7.1f}  outside the blind range")
                continue
            mark = ("beats blind" if r["beats_blind_at_05"] else
                    "LOSES to blind" if r["loses_to_blind_at_05"] else
                    "not distinguishable")
            print(f"  {r['dataset']:8s} {r['condition']:26s} {r['accuracy']:6.2f} at "
                  f"{r['achieved_mean_cost']:7.1f}  gap {r['gap']:+5.2f} "
                  f"[{r['gap_ci_low']:+5.2f}, {r['gap_ci_high']:+5.2f}]  {mark}")

    if power_rows:
        print("\n=== power: the near-ties are the pairs that matter ===")
        pw = pd.DataFrame(power_rows).sort_values("discordance_rate", ascending=False)
        for _, r in pw.head(5).iterrows():
            enough = "have enough" if r.current_n_sufficient else "under-powered at 1 pt"
            print(f"  {r.dataset:8s} {r.condition_a:22s} vs {r.condition_b:22s} "
                  f"discordance {r.discordance_rate:.3f}, need "
                  f"{r.n_for_80pct_power_at_1_point:5d}, have {r.current_n} ({enough}); "
                  f"resolvable now {r.resolvable_at_current_n} pt")


if __name__ == "__main__":
    main()
