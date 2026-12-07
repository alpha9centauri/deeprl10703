"""Score the frozen policies on held-out questions and export an analysis-ready archive."""
import os
import subprocess

import numpy as np

from data import ROOT, WORK, archived, load
from freeze import RESULT, file_hash, predictions, ridge_scores
from prompt_baseline import scores as prompt_scores
from train import Bank, Policy, checkpoint, restore, scores_file, write_scores


def committed_freeze():
    path = RESULT / "freeze.json"
    version = subprocess.check_output(["git", "show", f"HEAD:{path.relative_to(ROOT)}"], cwd=ROOT)
    if path.read_bytes() != version:
        raise ValueError("Commit the final development choices before opening test")
    config = load(path)
    for split in ("train", "dev"):
        if file_hash(WORK / "banks" / f"{split}.json.gz") != config[split + "_sha256"]:
            raise ValueError(f"The {split} bank changed after freezing")
    return config


def archived_columns(path, ids, keys):
    rows = archived(path)
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != set(ids):
        raise ValueError("Archived question IDs differ from the evaluation IDs")
    return np.array([[by_id[q][k] for k in keys] for q in ids], dtype=np.float32)


def main():
    config = committed_freeze()
    test, train = Bank("test"), Bank("train")
    if set(test.ids) & (set(train.ids) | set(Bank("dev").ids)):
        raise ValueError("The test set overlaps with training or development")
    result = dict(ids=test.ids, outcomes=test.values)
    result["native"] = archived_columns("runs/main1/test_final4-lam0.1-ckpt25_math.jsonl", test.ids,
                                        ("correct", "cost", "handoff", "handoff_at_start"))
    result["old_small"] = archived_columns("results/scored/sr-refsmall-math.jsonl", test.ids,
                                           ("correct", "gen_tokens"))
    adapted = None
    for arm, spec in config["arms"].items():
        scores = []
        for params in spec["configs"]:
            seed, step = params["seed"], spec["step"]
            src = checkpoint(seed, arm, step)
            if params["checkpoint_sha256"] and file_hash(src) != params["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint checksum differs for {seed}/{arm}")
            if not scores_file("test", seed, arm, step).exists():
                if arm == "ridge":
                    logits = ridge_scores(train, test)
                elif arm == "a1":
                    logits = prompt_scores(train, test, "test")
                elif arm == "frozen":
                    logits = test.score(Policy(), arm)
                else:
                    if adapted is None:
                        adapted = Policy()
                        adapted.adapt(seed)
                    restore(adapted, src)
                    logits = test.score(adapted, arm)
                write_scores("test", seed, arm, step, test, logits)
            scores.append(predictions(test, "test", seed, arm, step))
            print(f"test scores recorded for {arm} seed {seed}", flush=True)
        result[arm] = np.stack(scores)
    final = RESULT / "predictions.npz"
    tmp = final.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **result)
    os.replace(tmp, final)


if __name__ == "__main__":
    main()
