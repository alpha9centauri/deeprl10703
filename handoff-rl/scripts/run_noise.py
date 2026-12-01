"""Week 2 step 6 (amended): run-to-run noise, step 3 rerun vs Week 1.

This is the yardstick the router margins are compared against: two runs of the same
model with the same settings differ by this much purely from batched decoding.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASETS, SCORED, TABLES, read_jsonl


def main():
    rows = []
    for ds in DATASETS:
        a = {r["id"]: r for r in read_jsonl(SCORED / f"small-{ds}.jsonl")}
        b = {r["id"]: r for r in read_jsonl(SCORED / f"small-logprobs-{ds}.jsonl")}
        n = len(a)
        acc_a = 100.0 * sum(r["correct"] for r in a.values()) / n
        acc_b = 100.0 * sum(r["correct"] for r in b.values()) / n
        agree = 100.0 * sum(1 for k in a if a[k]["correct"] == b[k]["correct"]) / n
        rows.append({"dataset": ds, "n": n,
                     "accuracy_week1": round(acc_a, 2),
                     "accuracy_rerun": round(acc_b, 2),
                     "difference": round(acc_b - acc_a, 2),
                     "per_question_correctness_agreement_pct": round(agree, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "w2_run_noise.csv", index=False)
    print(df.to_string(index=False))
    print(f"wrote {TABLES/'w2_run_noise.csv'}")


if __name__ == "__main__":
    main()
