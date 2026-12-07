"""Read the small worker's state at token 256 using the archived generation IDs."""
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import PREFIX, WORK, load
from prompt_baseline import INSTRUCTION, MODEL, REVISION


def input_sequences(split, tokenizer):
    bank = load(WORK / "banks" / f"{split}.json.gz")
    eligible = {r["id"]: r for r in bank if r["dataset"] == "math" and r["ts"] > PREFIX}
    records = []
    for path in sorted((WORK / "raw" / "small" / f"math_{split}").glob("*.json.gz")):
        raw = load(path)
        if raw["meta"]["revision"] != REVISION or raw["meta"]["instruction"] != INSTRUCTION:
            raise ValueError(f"Unexpected worker settings in {path}")
        for row in raw["rows"]:
            qid = row["id"]
            if qid not in eligible:
                continue
            question = eligible[qid]
            prefix = row["prefix_ids"]
            if len(prefix) != PREFIX or row["prefix"] != question["prefix"]:
                raise ValueError(f"Checkpoint differs from the paired outcome for {qid}")
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": question["question"] + "\n" + INSTRUCTION}],
                tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(prompt, add_special_tokens=False) + prefix
            records.append((qid, torch.tensor(ids, dtype=torch.long)))
    if len(records) != len(eligible) or set(eligible) != {qid for qid, _ in records}:
        raise ValueError(f"Missing or repeated checkpoint states on {split}")
    return sorted(records, key=lambda record: len(record[1]))


@torch.inference_mode()
def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()
    for split in ("train", "dev"):
        records = input_sequences(split, tokenizer)
        states, surprisals = [], []
        for start in range(0, len(records), 12):
            batch = [token for _, token in records[start:start + 12]]
            ids = pad_sequence(batch, batch_first=True, padding_value=tokenizer.pad_token_id).to("cuda")
            lengths = torch.tensor([len(t) for t in batch], device="cuda")
            mask = torch.arange(ids.shape[1], device="cuda")[None, :] < lengths[:, None]
            hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            owner = torch.arange(len(batch), device="cuda")[:, None]
            pos = lengths[:, None] + torch.arange(-32, 0, device="cuda")[None, :]
            states.append(hidden[owner, pos].float().mean(1).cpu().numpy().astype(np.float16))
            scores = model.lm_head(hidden[owner, pos - 1]).float()
            emitted = scores.gather(-1, ids[owner, pos, None]).squeeze(-1)
            surprise = torch.logsumexp(scores, -1) - emitted
            stats = torch.stack([surprise.mean(1), surprise.std(1, unbiased=False)], dim=1)
            surprisals.append(stats.cpu().numpy())
        path = WORK / "embeddings" / f"checkpoint-{split}.npz"
        np.savez(path, ids=np.array([qid for qid, _ in records]), hidden=np.concatenate(states),
                 surprisal=np.concatenate(surprisals))
        print(f"Saved {len(records)} eligible {split} checkpoint states", flush=True)


if __name__ == "__main__":
    main()
