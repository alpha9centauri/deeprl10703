"""Pick the ConfidenceRouter threshold on train questions.

The router escalates when a segment's mean logprob falls below a threshold, so the
threshold is an operating point on one question: does low confidence in the tokens
just emitted predict that this worker is heading for a wrong answer. That is the
Week 2 handoff question asked at a checkpoint, and it is answered here from a
small-worker-only train run, with no dev question and no gateway run involved.

    python scripts/tune_confidence.py

A question that finishes inside its first segment never reaches a checkpoint, so no
threshold can route it. Those are reported separately, since they bound what the
controller can do at all.

The return threshold is a second operating point on the same signal, for stepping
back down a worker. Escalating is worth a false positive because it only costs
budget, but de-escalating risks the answer, so it is picked on precision instead of
Youden's J: the lowest threshold at which the cheap worker was right on at least
RETURN_PRECISION of train questions above it, with at least RETURN_SUPPORT of them
to read. Coverage at that point is reported, since a precise threshold nothing
clears is useless.

One assumption is worth stating. These segment means come from the small worker, and
at a de-escalation decision the controller is reading whichever worker it escalated
to. Treating the two as calibrated alike is a first cut, not something measured here.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TABLES

RETURN_PRECISION = 0.90
RETURN_SUPPORT = 20


def segment_means(run):
    """Per question, the mean logprob of each segment, in order."""
    means = defaultdict(list)
    for line in (run / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event.get("event") != "segment" or event.get("validation_error"):
            continue
        logprobs = (event.get("output") or {}).get("logprobs") or []
        if logprobs:
            means[event["id"]].append(sum(logprobs) / len(logprobs))
    return means


def auc(score, wrong):
    """Rank AUC of score predicting wrong, with ties at half credit."""
    pos, neg = score[wrong == 1], score[wrong == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    comparisons = pos[:, None] - neg[None, :]
    return float((np.sum(comparisons > 0) + 0.5 * np.sum(comparisons == 0)) / comparisons.size)


def return_threshold(signal, wrong, escalation):
    """Lowest threshold at or above `escalation` whose confident questions were right.

    Candidates below the escalation threshold are not usable: a band that inverts or
    closes to zero width makes every segment both escalate and step back, so when the
    precision target is only reachable down there the answer is that this signal
    supports no de-escalation rule and the controller keeps escalating only.
    """
    right = 1 - wrong
    best = None
    for t in np.unique(np.round(signal, 4)):
        if t <= escalation:
            continue
        above = signal >= t
        if above.sum() < RETURN_SUPPORT:
            continue
        precision, coverage = float(right[above].mean()), float(above.mean())
        if precision >= RETURN_PRECISION:
            return float(t), precision, coverage, True
        if best is None or precision > best[1]:
            best = (float(t), precision, coverage)
    if best is None:
        return None, float("nan"), 0.0, False
    return best[0], best[1], best[2], False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--tag", default="w5")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args()

    rows, chosen = [], {}
    for dataset in ("gsm8k", "math"):
        run = args.runs / f"tune-{dataset}-small"
        if not (run / "scored.jsonl").exists():
            print(f"{dataset}: no scored train run at {run}, skipping")
            continue
        correct = {r["id"]: bool(r["correct"])
                   for r in map(json.loads, (run / "scored.jsonl").read_text().splitlines())}
        means = segment_means(run)

        decidable = [i for i in correct if len(means.get(i, [])) >= 2]
        single = len(correct) - len(decidable)
        signal = np.array([means[i][0] for i in decidable])
        wrong = np.array([0 if correct[i] else 1 for i in decidable])

        # low confidence should mark the wrong answers, so negate for the ranking
        area = auc(-signal, wrong)
        best = None
        for threshold in np.unique(np.round(signal, 4)):
            escalate = signal < threshold
            tpr = float(escalate[wrong == 1].mean()) if (wrong == 1).any() else 0.0
            fpr = float(escalate[wrong == 0].mean()) if (wrong == 0).any() else 0.0
            rows.append({
                "dataset": dataset, "threshold": round(float(threshold), 4),
                "escalation_rate": round(float(escalate.mean()), 4),
                "tpr": round(tpr, 4), "fpr": round(fpr, 4),
                "youden_j": round(tpr - fpr, 4),
            })
            if best is None or tpr - fpr > best[1]:
                best = (float(threshold), tpr - fpr, float(escalate.mean()), tpr, fpr)

        ret, precision, coverage, met = return_threshold(signal, wrong, best[0])

        chosen[dataset] = {
            "threshold": round(best[0], 4), "youden_j": round(best[1], 4),
            "escalation_rate": round(best[2], 4), "tpr": round(best[3], 4),
            "fpr": round(best[4], 4), "auc": round(area, 4),
            "return_threshold": None if ret is None else round(ret, 4),
            "return_precision": round(precision, 4),
            "return_coverage": round(coverage, 4),
            "return_target_met": met,
            "n_decidable": len(decidable), "n_single_segment": single,
            "wrong_rate": round(float(wrong.mean()), 4),
        }

    if not chosen:
        raise SystemExit("no tuning runs found; run the small worker on train first")

    sweep = args.out_dir / f"{args.tag}_confidence_sweep.csv"
    pd.DataFrame(rows).to_csv(sweep, index=False)
    picked = args.out_dir / f"{args.tag}_confidence_threshold.csv"
    pd.DataFrame([{"dataset": d, **v} for d, v in chosen.items()]).to_csv(picked, index=False)
    print(f"wrote {sweep}\nwrote {picked}\n")

    print("=== threshold chosen on train, by Youden's J ===")
    for dataset, v in chosen.items():
        print(f"\n  {dataset}")
        print(f"    threshold         {v['threshold']:+.4f}")
        print(f"    AUC               {v['auc']:.3f}  (confidence predicting a wrong answer)")
        print(f"    escalation rate   {v['escalation_rate']:.3f} of decidable questions")
        print(f"    tpr / fpr         {v['tpr']:.3f} / {v['fpr']:.3f}")
        print(f"    decidable         {v['n_decidable']}, single segment "
              f"{v['n_single_segment']} (no checkpoint, unroutable)")
        print(f"    small wrong on    {v['wrong_rate']:.3f} of decidable questions")
        if v["return_threshold"] is None:
            print("    return threshold  none usable above the escalation point, "
                  "so this dataset escalates only")
            continue
        note = "" if v["return_target_met"] else f"  (short of the {RETURN_PRECISION:.2f} target)"
        print(f"    return threshold  {v['return_threshold']:+.4f}{note}")
        print(f"    at precision      {v['return_precision']:.3f} over "
              f"{v['return_coverage']:.3f} of decidable questions")


if __name__ == "__main__":
    main()
