"""Run one fixed-threshold decision from the selected gateway or handoff checkpoint."""
import argparse
import json
from pathlib import Path

from data import HERE, PREFIX, load
from freeze import file_hash
from laya_policy import Policy, state_text
from prompt_baseline import MODEL, REVISION
from train import checkpoint, restore


def decide(arm, seed, question, prefix_ids=None):
    if not question.strip():
        raise ValueError("Supply a nonempty question")
    stage = "entry" if prefix_ids is None else "late"
    if stage == "entry" and arm == "handoff":
        return dict(stage=stage, action="start_small")
    if stage == "late" and arm == "gateway":
        return dict(stage=stage, action="finish_small")
    row = {"question":question}
    if stage == "late":
        from transformers import AutoTokenizer
        if len(prefix_ids) != PREFIX or not all(type(t) is int for t in prefix_ids):
            raise ValueError("The checkpoint requires the first 256 emitted Qwen token IDs")
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        row["prefix"] = tokenizer.decode(prefix_ids, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False).rstrip("\ufffd")
    config = load(HERE/"results/freeze.json")["arms"][arm]
    params = next(cfg for cfg in config["configs"] if cfg["seed"] == seed)
    path = checkpoint(seed, arm, config["step"])
    if file_hash(path) != params["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint checksum differs from the development freeze")
    policy = Policy()
    policy.adapt(seed)
    restore(policy, path)
    logit, _ = policy.live(state_text(row, stage), stage)
    cut = params["thresholds"][int(stage=="late")][params["deployment_index"]]
    actions = ("start_small", "run_large") if stage == "entry" else ("finish_small", "restart_large")
    return dict(stage=stage, action=actions[int(logit>cut)], logit_difference=logit, threshold=cut)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["gateway","handoff","combined"], required=True)
    parser.add_argument("--seed", type=int, choices=range(6101,6106), default=6101)
    parser.add_argument("--question", required=True)
    parser.add_argument("--prefix-ids", type=Path, help="JSON of 256 token IDs from a still-running small worker")
    args = parser.parse_args()
    print(json.dumps(decide(args.arm, args.seed, args.question, load(args.prefix_ids) if args.prefix_ids else None)))
