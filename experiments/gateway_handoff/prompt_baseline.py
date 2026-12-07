"""Refit the E1 A1 question router on the common worker bank."""
import argparse

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data import WORK, questions

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def extract(splits, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left", local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                      local_files_only=True).to(device).eval()
    for split in splits:
        rows = questions(split)
        out = WORK / "embeddings" / f"{split}.npz"
        out.parent.mkdir(exist_ok=True, parents=True)
        if out.exists():
            continue
        states = []
        with torch.inference_mode():
            for start in range(0, len(rows), 16):
                prompts = [tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["question"] + "\n" + INSTRUCTION}],
                    tokenize=False, add_generation_prompt=True) for row in rows[start:start+16]]
                batch = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
                last = model(**batch, use_cache=False).last_hidden_state[:, -1]
                states.append(last.float().cpu().numpy().astype(np.float16))
        tmp = out.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, ids=np.array([r["id"] for r in rows]), values=np.concatenate(states))
        tmp.replace(out)
        print(f"Saved {split} prompt states ({len(rows)} questions)", flush=True)


def embedding(split, bank):
    with np.load(WORK / "embeddings" / f"{split}.npz") as data:
        if not np.array_equal(bank.ids, data["ids"]):
            raise ValueError("Misaligned prompt embeddings")
        return data["values"].astype(np.float32)


def scores(train, bank, split):
    mask = np.array([r["dataset"] == "math" for r in train.rows])
    pca = PCA(32, random_state=0)
    scaler = StandardScaler()
    features = scaler.fit_transform(pca.fit_transform(embedding("train", train)[mask]))
    eval_features = scaler.transform(pca.transform(embedding(split, bank)))
    priors = [LogisticRegression(C=1.0, max_iter=5000).fit(features, y[mask]).predict_proba(eval_features)[:, 1]
              for y in train.values[:, :2].T]
    gain = priors[1]-priors[0]
    return np.column_stack([gain, np.zeros_like(gain)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=["train", "dev", "test", "fresh"], required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    extract(args.splits, args.device)
