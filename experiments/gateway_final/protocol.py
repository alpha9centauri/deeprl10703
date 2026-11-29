"""Shared experiment contract and reproducible, nested question samples."""
import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import MODELS, read_jsonl, split_file

SEED = 10703
CHECKPOINT = 256
MAX_OUTPUT = 2048
CONTEXT = 4096
WEIGHTS = {"medium": 2, "large": 5}
REVISIONS = {"medium": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
             "large": "a09a35458c702b33eeacc393d103063234e8bc28"}
ART = HERE / "artifacts"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    raw = (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=None if path.suffix == ".gz" else 2,
                      allow_nan=False) + "\n").encode()
    tmp.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)
    os.replace(tmp, path)


def load(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def sample(split, n):
    rows = read_jsonl(split_file("math", split))
    if not 0 < n <= len(rows):
        raise ValueError("Sample is outside the split")
    # Largest cumulative deficit gives nested, approximately proportional prefixes.
    cells = collections.defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        cells[(row["subject"], row["level"])].append(row["id"])
    rng = random.Random(SEED)
    sizes = {k: len(v) for k, v in cells.items()}
    for k in sorted(cells):
        rng.shuffle(cells[k])
    used = collections.Counter()
    result = []
    for i in range(n):
        k = max((k for k in sorted(cells) if cells[k]),
                key=lambda k: (i+1)*sizes[k] - len(rows)*used[k])
        used[k] += 1
        result.append(cells[k].pop())
    return {"split": split, "source_sha256": sha(split_file("math", split)), "seed": SEED, "ids": result}


def archived_reference():
    paired = {}
    files = {}
    for worker in ("small", "medium", "large"):
        path = ROOT / "results" / "scored" / f"{worker}-math-dev.jsonl"
        rows = read_jsonl(path)
        if any(r["split"] != "dev" or r["model"] != MODELS[worker] for r in rows):
            raise ValueError(f"Unexpected source in {path}")
        paired[worker] = {r["id"]: r for r in rows}
        if len(rows) != len(paired[worker]):
            raise ValueError(f"Duplicate question in {path}")
        files[str(path.relative_to(ROOT))] = sha(path)
    ids = paired["medium"].keys()
    if not all(ids == by_id.keys() for by_id in paired.values()):
        raise ValueError("Unpaired worker IDs")
    n = len(ids)
    summary = {}
    for w, by_id in paired.items():
        summary[w] = {"accuracy": sum(r["correct"] for r in by_id.values())/n,
                      "mean_cost": sum(r["gen_tokens"]*WEIGHTS.get(w, 1) for r in by_id.values())/n}
    mix = []
    for ratio in (0.6, 0.8):
        mid, big = summary["medium"], summary["large"]
        p = (ratio*big["mean_cost"] - mid["mean_cost"])/(big["mean_cost"]-mid["mean_cost"])
        mix.append({"cost_fraction_7b": ratio, "probability_7b": p,
                    "expected_accuracy": p*big["accuracy"]+(1-p)*mid["accuracy"]})
    cells = collections.Counter(f'{int(paired["medium"][i]["correct"])}{int(paired["large"][i]["correct"])}' for i in ids)
    return {"source": "archived direct completions, no weighted cap", "n": n, "files_sha256": files,
            "workers": summary, "blind_mixtures": mix, "correctness_3b_7b": cells,
            "3b_longer_than_checkpoint": sum(paired["medium"][i]["gen_tokens"] > CHECKPOINT for i in ids)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, default=ART)
    args = cli.parse_args()
    for split, n in (("train", 1000), ("dev", 600)):
        save(args.output / f"{split}-ids.json", sample(split, n))
    save(args.output / "archived-math-dev.json", archived_reference())
