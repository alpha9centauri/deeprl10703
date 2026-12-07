"""Assemble paired outcomes by question ID. Keep router inputs separate from rewards."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "runs" / "gateway-handoff"
HANDOFF = "603fa98ad40f1af7a1662716fbbc2de5039afb20"
PREFIX = 256
CBIG = 2210.64
LAMBDA = 0.3
DIVERSE_SPLITS = ("mixtrain", "mixdev", "mixtest", "reserve")


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0) if path.suffix == ".gz" else raw)
    os.replace(tmp, path)


def load(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def archived(relpath):
    raw = subprocess.check_output(["git", "show", f"{HANDOFF}:handoff-rl/{relpath}"], cwd=ROOT)
    return [json.loads(line) for line in raw.splitlines()]


def questions(split):
    if split in DIVERSE_SPLITS:
        return load(HERE / "results/diversity/questions.json.gz")[split]
    if split == "fresh":
        return load(HERE/"results/followup-questions.json.gz")
    rows = []
    datasets = ("math", "gsm8k") if split == "train" else (("gsm8k",) if split == "transfer" else ("math",))
    for ds in datasets:
        source_split = "test" if split == "transfer" else split
        path = ROOT / "data/splits" / f"{ds}_{source_split}.jsonl"
        candidates = [json.loads(line) for line in path.read_text().splitlines()]
        if split == "dev":
            idx = sorted(np.random.default_rng(40203).choice(len(candidates), 1000, replace=False))
            candidates = [candidates[i] for i in idx]
        if split == "train":
            warm = set(np.random.default_rng(40201).choice(len(candidates), 2000, replace=False))
            for i, row in enumerate(candidates):
                row["role"] = "warm" if i in warm else "rl"
        rows.extend(candidates)
    return rows


def score_file(task):
    sys.path.insert(0, str(ROOT / "scripts"))
    from score import score_one
    path, gold = task
    raw = load(path)
    if raw["meta"]["vllm"] != "0.19.1" or raw["meta"]["transformers"] != "5.20.2":
        raise ValueError(f"Unexpected worker software in {path}")
    scored = []
    for row in raw["rows"]:
        correct, note = score_one(gold[row["id"]], row["text"])
        scored.append(dict(id=row["id"], tokens=row["tokens"], correct=correct, note=note,
                           prefix=row.get("prefix", "")))
    final = WORK / "scored" / path.relative_to(WORK / "raw")
    save(final, dict(raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=scored))
    return len(scored)


def score_available(split):
    from concurrent.futures import ProcessPoolExecutor
    src = {r["id"]: r["gold"] for r in questions(split)}
    tasks = []
    for path in sorted((WORK / "raw").glob(f"*/*_{split}/*.json.gz")):
        target = WORK / "scored" / path.relative_to(WORK / "raw")
        if target.exists() and load(target)["raw_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest():
            continue
        ids = [r["id"] for r in load(path)["rows"]]
        tasks.append((path, {qid: src[qid] for qid in ids}))
    if tasks:
        with ProcessPoolExecutor(max_workers=min(6, len(tasks))) as pool:
            print(f"{split}: scored {sum(pool.map(score_file, tasks))} worker answers", flush=True)


def make_bank(split):
    source = questions(split)
    records = {}
    for worker in ("small", "large"):
        if worker == "large" and split in ("test","transfer"):
            ds = "gsm8k" if split == "transfer" else "math"
            rows = [dict(id=r["id"], correct=r["correct"], tokens=r["gen_tokens"])
                    for r in archived(f"results/scored/sr-refbig-{ds}.jsonl")]
        else:
            files = sorted((WORK / "scored" / worker).glob(f"*_{split}/*.json.gz"))
            rows = [r for path in files for r in load(path)["rows"]]
        index = {r["id"]: r for r in rows}
        if len(rows) != len(index) or set(index) != {r["id"] for r in source}:
            raise ValueError(f"{split}/{worker}: {len(index)} unique outcomes for {len(source)} questions")
        records[worker] = index
    rows = []
    for row in source:
        qid = row["id"]
        s, b = records["small"][qid], records["large"][qid]
        if (s["tokens"] > PREFIX) != bool(s["prefix"]):
            raise ValueError(f"Missing or ineligible prefix for {qid}")
        rows.append(dict(id=qid, question=row["question"], dataset=row["dataset"], role=row.get("role", split),
                         prefix=s["prefix"], ys=int(s["correct"]), yb=int(b["correct"]),
                         ts=s["tokens"], tb=b["tokens"]))
    save(WORK / "banks" / f"{split}.json.gz", rows)
    return rows


if __name__ == "__main__":
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("split", choices=["train", "dev", "test", "transfer", "fresh", *DIVERSE_SPLITS])
    parse.add_argument("--score-only", action="store_true")
    args = parse.parse_args()
    score_available(args.split)
    if not args.score_only:
        print(f"{len(make_bank(args.split))} paired {args.split} rows")
