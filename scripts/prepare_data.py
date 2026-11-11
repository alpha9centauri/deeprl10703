"""Download GSM8K test and MATH-500 and save them as JSONL with stable ids.

CPU only. Run once; the JSONL files in data/ are what every later step reads, so
the question set cannot drift between runs.
"""
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, write_jsonl


def gsm8k():
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for i, ex in enumerate(ds):
        ans = ex["answer"]
        if "####" not in ans:
            raise ValueError(f"gsm8k row {i} has no '####' marker")
        # the gold answer is the number after the #### marker
        gold = ans.split("####")[-1].strip().replace(",", "")
        rows.append(
            {
                "id": f"gsm8k-{i:04d}",
                "dataset": "gsm8k",
                "question": ex["question"],
                "gold": gold,
                "level": None,
                "subject": None,
            }
        )
    return rows


def math500():
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = []
    for i, ex in enumerate(ds):
        rows.append(
            {
                "id": f"math500-{i:04d}",
                "dataset": "math500",
                "question": ex["problem"],
                "gold": ex["answer"],
                "level": ex.get("level"),
                "subject": ex.get("subject"),
            }
        )
    return rows


def main():
    g = gsm8k()
    m = math500()
    pg = write_jsonl(DATA / "gsm8k_test.jsonl", g)
    pm = write_jsonl(DATA / "math500_test.jsonl", m)
    print(f"gsm8k:    {len(g):5d} questions -> {pg}")
    print(f"math500:  {len(m):5d} questions -> {pm}")
    levels = {}
    for r in m:
        levels[r["level"]] = levels.get(r["level"], 0) + 1
    print(f"math500 level counts: "
          f"{dict(sorted(levels.items(), key=lambda kv: str(kv[0])))}")
    assert len(g) == 1319, f"expected 1319 GSM8K test questions, got {len(g)}"
    assert len(m) == 500, f"expected 500 MATH-500 questions, got {len(m)}"
    print("counts match the spec (1319 / 500)")


if __name__ == "__main__":
    main()
