"""Score the stage 2 preregistration against what the runs actually did.

Reads prereg/prereg_week5_stage2_predictions.json, which was committed before any
stage 2 run started, and the tables those runs produced. Writes
tables/predictions_vs_actual_w5s2.csv in the same shape as the earlier weeks'
prediction tables: quantity, predicted, actual, difference, note.

    python scripts/score_stage2.py

The boolean predictions each need a rule for what would count as true, and the rule
is written here rather than decided while reading the numbers. Where a prediction
turned out to be ambiguous as written, the note says so and the quantity is scored
on the reading the preregistration's prose supports, not the one that flatters it.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PREREG, TABLES

WORKERS = ("small", "medium", "large")


def curve_value(curve, dataset, budget, condition):
    hit = curve[(curve.dataset == dataset) & (curve.budget == budget)
                & (curve.condition == condition)]
    return None if hit.empty else float(hit.accuracy.iloc[0])


def gap(gaps, dataset, budget, condition="conf3"):
    hit = gaps[(gaps.dataset == dataset) & (gaps.budget == budget)
               & (gaps.condition == condition)]
    return None if hit.empty else float(hit.gap_over_small.iloc[0])


def ordering(curve, dataset, budget):
    return {w: curve_value(curve, dataset, budget, w) for w in WORKERS}


def main():
    pred = json.loads((PREREG / "prereg_week5_stage2_predictions.json").read_text())
    curve = pd.read_csv(TABLES / "w5_s2_budget_curve.csv")
    gaps = pd.read_csv(TABLES / "w5_s2_gap_over_small.csv")
    drift = pd.read_csv(TABLES / "w5_s2_replicate_drift.csv")
    pairs = pd.concat([pd.read_csv(TABLES / f"w5_s2_{t}_gateway_pairs.csv")
                       for t in ("b1024", "b4096")])
    blind = pd.concat([pd.read_csv(TABLES / f"w5_s2_{t}_equal_cost_reference.csv")
                       for t in ("b1024", "b4096")])

    size = drift["diff"].abs()
    fixed = drift[drift["mode"] == "fixed"]
    routed = drift[drift["mode"] != "fixed"]
    cost_move = lambda d: ((d.cost_b - d.cost_a).abs() / d.cost_a).mean()

    actual = {
        "drift_mean_abs_diff_math": round(float(size.mean()), 2),
        "drift_max_abs_diff_math": round(float(size.max()), 2),
        "drift_pairs_resolved_at_05": int(drift.resolved_at_05.sum()),
        "drift_pairs_total": int(len(drift)),
        "drift_flipped_answers_low": int(drift.answers_flipped.min()),
        "drift_flipped_answers_high": int(drift.answers_flipped.max()),
        "drift_fixed_cost_moves_more_than_checkpoint":
            bool(cost_move(fixed) > cost_move(routed)),
    }
    notes = {
        "drift_fixed_cost_moves_more_than_checkpoint":
            f"fixed {100 * cost_move(fixed):.1f}% vs routed {100 * cost_move(routed):.1f}%; "
            "fixed did drift more in accuracy",
    }

    for key in pred:
        if not key.startswith("acc_"):
            continue
        _, dataset, condition, budget = key.split("_")
        actual[key] = curve_value(curve, dataset, int(budget[1:]), condition)

    math4096 = ordering(curve, "math", 4096)
    actual["math_ordering_reinverts_by_b4096"] = bool(
        math4096["medium"] >= math4096["small"] and math4096["large"] >= math4096["small"])
    notes["math_ordering_reinverts_by_b4096"] = (
        f"3B {math4096['medium']:.0f}, 7B {math4096['large']:.0f}, "
        f"1.5B {math4096['small']:.0f}; the 7B ties the 3B rather than passing it, and "
        "at 75 it is still 9 points under its uncapped 84, so 4,096 units does not "
        "fully unbind it")

    gains = {ds: {w: curve_value(curve, ds, 4096, w) - curve_value(curve, ds, 1024, w)
                  for w in WORKERS} for ds in ("math", "gsm8k")}
    actual["large_is_steepest_curve"] = bool(all(
        g["large"] == max(g.values()) and g["large"] > 50 and g["small"] < 15
        for g in gains.values()))
    notes["large_is_steepest_curve"] = (
        f"7B gains {gains['math']['large']:+.0f} on MATH and "
        f"{gains['gsm8k']['large']:+.0f} on GSM8K; the 1.5B gains "
        f"{gains['math']['small']:+.0f} and {gains['gsm8k']['small']:+.0f}")

    edge = {b: gap(gaps, "math", b) for b in (1024, 2048, 4096)}
    actual["conf3_edge_over_small_is_non_monotone_peaking_at_b2048"] = bool(
        edge[2048] > edge[1024] and edge[2048] > edge[4096])
    notes["conf3_edge_over_small_is_non_monotone_peaking_at_b2048"] = (
        f"MATH {edge[1024]:+.2f} / {edge[2048]:+.2f} / {edge[4096]:+.2f}; GSM8K peaks at "
        "2,048 too")

    at1024 = gaps[(gaps.dataset == "math") & (gaps.budget == 1024)
                  & (gaps.condition == "conf3")].iloc[0]
    actual["conf3_within_2_points_of_small_at_b1024"] = bool(abs(edge[1024]) <= 2)
    notes["conf3_within_2_points_of_small_at_b1024"] = (
        f"MATH gap {edge[1024]:+.2f} [{at1024.ci_low:+.2f}, {at1024.ci_high:+.2f}]")

    beats = [(b, c, curve_value(curve, "math", b, c))
             for b in (1024, 2048, 4096) for c in ("small", "large", "gw3", "conf3")
             if curve_value(curve, "math", b, c) > curve_value(curve, "math", b, "medium")]
    actual["nothing_beats_always_medium_on_math_at_any_budget"] = not beats
    notes["nothing_beats_always_medium_on_math_at_any_budget"] = (
        "; ".join(f"{c} beats the 3B at {b} by "
                  f"{v - curve_value(curve, 'math', b, 'medium'):.0f}" for b, c, v in beats)
        or "no condition beats it at any budget")

    monotone = {b: (lambda o: o["small"] <= o["medium"] <= o["large"])(
        ordering(curve, "gsm8k", b)) for b in (1024, 2048, 4096)}
    actual["gsm8k_inversion_only_at_b1024"] = bool(
        not monotone[1024] and monotone[2048] and monotone[4096])
    notes["gsm8k_inversion_only_at_b1024"] = (
        "the 7B collapse is only at 1,024 (27.0, under the predicted 55), but the 3B "
        "stays above the 7B at every budget, and does so on these 100 questions "
        "uncapped too (95.0 vs 94.0), so the residual inversion is the question "
        "sample and not the budget")

    gsm = pairs[pairs.dataset == "gsm8k"]
    resolved = gsm[gsm.significant_at_05]
    actual["gsm8k_resolves_no_pair_at_any_budget"] = bool(resolved.empty)
    notes["gsm8k_resolves_no_pair_at_any_budget"] = (
        f"{len(resolved)} of {len(gsm)} pairs resolve at 1,024 and 4,096, every one of "
        "them against the 7B at 1,024, where it scores 27.0; no pair among the cheap "
        "workers and the controllers resolves")

    out_of_range = blind[~blind.in_range]
    actual["some_gateway_condition_leaves_blind_range_at_b4096"] = bool(
        out_of_range.condition.str.contains("b4096").any())
    notes["some_gateway_condition_leaves_blind_range_at_b4096"] = (
        "; ".join(sorted(out_of_range.condition)) + " spend outside the registered "
        "blind range, so no equal-cost comparison exists for them")

    rows = []
    for key, want in pred.items():
        got = actual.get(key)
        if isinstance(want, bool) or isinstance(got, bool):
            diff = "" if got is None else ("hit" if bool(got) == bool(want) else "MISS")
        elif got is None:
            diff = ""
        else:
            diff = round(float(got) - float(want), 2)
        rows.append({"quantity": key, "predicted": want, "actual": got,
                     "difference": diff, "note": notes.get(key, "")})

    table = pd.DataFrame(rows)
    path = TABLES / "predictions_vs_actual_w5s2.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path}\n")

    numeric = table[table.difference.apply(lambda d: isinstance(d, float))]
    booleans = table[table.difference.isin(("hit", "MISS"))]
    print("=== numeric predictions ===")
    for r in numeric.itertuples():
        print(f"  {r.quantity:42} predicted {float(r.predicted):7.2f}  "
              f"actual {float(r.actual):7.2f}  {r.difference:+.2f}")
    print(f"\n  mean absolute error {numeric.difference.abs().mean():.2f}, "
          f"largest {numeric.difference.abs().max():.2f} "
          f"({numeric.loc[numeric.difference.abs().idxmax(), 'quantity']})")
    print("\n=== claims ===")
    for r in booleans.itertuples():
        print(f"  {r.difference:5} {r.quantity}")
        if r.note:
            print(f"        {r.note}")
    print(f"\n  {(booleans.difference == 'hit').sum()} of {len(booleans)} claims held")


if __name__ == "__main__":
    main()
