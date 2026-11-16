"""Week 2b C2: fixed training and evaluation subsets for the GRPO smoke test.

512 GSM8K train questions and 200 GSM8K test questions, each drawn with a recorded
seed. The eval ids are a subset of the Week 1 GSM8K test set, so the C3 gate can
compare against Week 1's own result on exactly those questions.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, ROOT, read_jsonl, write_jsonl

TRAIN_SEED, EVAL_SEED = 20261104, 20261105
N_TRAIN, N_EVAL = 512, 200
OUT = ROOT / "runs" / "grpo-smoke"


def main():
    from datasets import load_dataset
    OUT.mkdir(parents=True, exist_ok=True)

    tr = load_dataset("openai/gsm8k", "main", split="train")
    rng = np.random.default_rng(TRAIN_SEED)
    idx = sorted(rng.choice(len(tr), size=N_TRAIN, replace=False).tolist())
    train = [{"id": f"gsm8k-train-{i:05d}", "question": tr[i]["question"],
              "gold": tr[i]["answer"].split("####")[-1].strip().replace(",", "")}
             for i in idx]
    write_jsonl(OUT / "train_512.jsonl", train)

    test = read_jsonl(DATA / "gsm8k_test.jsonl")
    rng = np.random.default_rng(EVAL_SEED)
    eidx = sorted(rng.choice(len(test), size=N_EVAL, replace=False).tolist())
    ev = [test[i] for i in eidx]
    write_jsonl(OUT / "eval_200.jsonl", ev)

    (OUT / "subsets.json").write_text(json.dumps({
        "train_seed": TRAIN_SEED, "eval_seed": EVAL_SEED,
        "n_train": len(train), "n_eval": len(ev),
        "train_source": "openai/gsm8k main train",
        "eval_source": "data/gsm8k_test.jsonl (Week 1 test set)",
        "train_ids": [r["id"] for r in train], "eval_ids": [r["id"] for r in ev],
    }, indent=2))
    print(f"train {len(train)} -> {OUT/'train_512.jsonl'}  (seed {TRAIN_SEED})")
    print(f"eval  {len(ev)} -> {OUT/'eval_200.jsonl'}   (seed {EVAL_SEED})")
    print(f"id lists -> {OUT/'subsets.json'}")


if __name__ == "__main__":
    main()
