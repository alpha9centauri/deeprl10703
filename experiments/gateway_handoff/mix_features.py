"""Cache observable Laya inputs and the small worker's state at three prefix windows."""
import argparse
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import PREFIX, WORK, load, questions
from laya_policy import Policy
from prompt_baseline import INSTRUCTION, MODEL, REVISION, extract

ENDS = (64, 128, 256)


def small_records(split):
    index = {r["id"]: r["question"] for r in questions(split)}
    received, eligible = set(), []
    for path in sorted((WORK / "raw/small").glob(f"*_{split}/*.json.gz")):
        raw = load(path)
        if raw["meta"]["revision"] != REVISION or raw["meta"]["instruction"] != INSTRUCTION:
            raise ValueError(f"Unexpected worker in {path}")
        for row in raw["rows"]:
            qid = row["id"]
            if qid not in index or qid in received:
                raise ValueError(f"Unexpected or repeated small completion {qid}")
            received.add(qid)
            if row["tokens"] > PREFIX:
                if len(row["prefix_ids"]) != PREFIX:
                    raise ValueError(f"Incomplete checkpoint for {qid}")
                eligible.append(dict(id=qid, question=index[qid], prefix=row["prefix"], tokens=row["prefix_ids"]))
    if received != set(index):
        raise ValueError(f"Incomplete small-worker collection for {split}: {len(received)} of {len(index)}")
    return eligible


@torch.inference_mode()
def trajectory(split, records, tok, model):
    path = WORK / "embeddings" / f"trajectory-{split}.npz"
    if path.exists():
        with np.load(path) as cache:
            np.testing.assert_array_equal(cache["ids"], [r["id"] for r in records])
        return
    seqs = []
    for row in records:
        prompt = tok.apply_chat_template([{"role": "user", "content": row["question"] + "\n" + INSTRUCTION}],
                                         tokenize=False, add_generation_prompt=True)
        seqs.append(torch.tensor(tok.encode(prompt, add_special_tokens=False) + row["tokens"]))
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    states = np.empty((len(records), len(ENDS), model.config.hidden_size), dtype=np.float16)
    summary = np.empty((len(records), len(ENDS), 2), dtype=np.float32)
    for start in range(0, len(order), 12):
        idx = order[start:start + 12]
        ids = pad_sequence([seqs[i] for i in idx], batch_first=True, padding_value=tok.pad_token_id).cuda()
        length = torch.tensor([len(seqs[i]) for i in idx], device="cuda")
        mask = torch.arange(ids.shape[1], device="cuda")[None, :] < length[:, None]
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        owner = torch.arange(len(idx), device="cuda")[:, None]
        for j, end in enumerate(ENDS):
            pos = (length - PREFIX + end)[:, None] + torch.arange(-32, 0, device="cuda")
            states[idx, j] = hidden[owner, pos].float().mean(1).cpu().numpy()
            scores = model.lm_head(hidden[owner, pos - 1]).float()
            surprise = torch.logsumexp(scores, -1) - scores.gather(-1, ids[owner, pos, None]).squeeze(-1)
            summary[idx, j] = torch.stack([surprise.mean(1), surprise.std(1, unbiased=False)], 1).cpu().numpy()
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as output:
        np.savez(output, ids=np.array([r["id"] for r in records]), hidden=states, surprisal=summary)
    tmp.replace(path)


def main(phase, splits):
    if phase == "entry":
        extract(splits, "cuda")
        policy = Policy()
        for split in splits:
            policy.cache(questions(split), "entry")
            print(f"{split}: entry inputs complete", flush=True)
        return
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                                                dtype=torch.bfloat16).cuda().eval()
    rows = {split: small_records(split) for split in splits}
    for split, records in rows.items():
        trajectory(split, records, tok, model)
        print(f"{split}: {len(records)} worker trajectories", flush=True)
    del model
    torch.cuda.empty_cache()
    policy = Policy()
    for split, records in rows.items():
        policy.cache(records, "late")
        print(f"{split}: late inputs complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["entry", "late"])
    ap.add_argument("splits", nargs="+")
    args = ap.parse_args()
    main(args.phase, args.splits)
