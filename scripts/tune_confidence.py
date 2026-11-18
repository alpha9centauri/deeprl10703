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

        chosen[dataset] = {
            "threshold": round(best[0], 4), "youden_j": round(best[1], 4),
            "escalation_rate": round(best[2], 4), "tpr": round(best[3], 4),
            "fpr": round(best[4], 4), "auc": round(area, 4),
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


if __name__ == "__main__":
    main()
