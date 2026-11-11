"""Build the two result tables from the scored baseline runs. CPU only.

  tables/baselines.csv       model, dataset, accuracy, mean generated tokens
  tables/reference_check.csv our accuracy beside the number Qwen published, with
                             the source link and the difference

The reference check is a sanity check on the pipeline, not a result: if our number
for a model is far from the published one, something in the prompt, the chat
template or the scoring is wrong, and the baselines should not be trusted.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASETS, SCORED, TABLES, read_jsonl

NAME = {"small": "Qwen2.5-1.5B-Instruct", "big": "Qwen2.5-7B-Instruct"}

# Published by the Qwen team for the instruction-tuned models. The GSM8K column is
# GSM8K; the MATH column is the full MATH benchmark, and MATH-500 is a 500-problem
# subset of it, so a small difference there is expected.
SOURCE = "https://qwenlm.github.io/blog/qwen2.5-llm/"
PUBLISHED = {
    ("small", "gsm8k"): 73.2,
    ("small", "math500"): 55.2,
    ("big", "gsm8k"): 91.6,
    ("big", "math500"): 75.5,
}
TOLERANCE = 3.0


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    base, ref = [], []
    for tag in ("small", "big"):
        for ds in DATASETS:
            rows = read_jsonl(SCORED / f"{tag}-{ds}.jsonl")
            acc = 100.0 * sum(r["correct"] for r in rows) / len(rows)
            tok = sum(r["gen_tokens"] for r in rows) / len(rows)
            base.append({"model": NAME[tag], "dataset": ds,
                         "accuracy": round(acc, 2), "mean_gen_tokens": round(tok, 1),
                         "n": len(rows)})
            pub = PUBLISHED[(tag, ds)]
            ref.append({"model": NAME[tag], "dataset": ds,
                        "our_accuracy": round(acc, 2), "published_accuracy": pub,
                        "difference": round(acc - pub, 2),
                        "within_3_points": abs(acc - pub) <= TOLERANCE,
                        "published_benchmark": "GSM8K" if ds == "gsm8k" else "MATH",
                        "source": SOURCE})

    b = pd.DataFrame(base).sort_values(["dataset", "model"])
    r = pd.DataFrame(ref).sort_values(["dataset", "model"])
    b.to_csv(TABLES / "baselines.csv", index=False)
    r.to_csv(TABLES / "reference_check.csv", index=False)
    print(b.to_string(index=False))
    print()
    print(r.drop(columns=["source"]).to_string(index=False))
    print()
    worst = r["difference"].abs().max()
    print(f"worst absolute difference: {worst:.2f} points (tolerance {TOLERANCE})")
    print(f"reference check: {'PASSED' if r['within_3_points'].all() else 'FAILED'}")
    print(f"source: {SOURCE}")
    print(f"\nwrote {TABLES/'baselines.csv'}")
    print(f"wrote {TABLES/'reference_check.csv'}")


if __name__ == "__main__":
    main()
