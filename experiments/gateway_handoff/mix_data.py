"""Build the diverse training pool and two natural evaluation populations."""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import numpy as np
import pyarrow.parquet as pq

from data import HERE, ROOT, WORK, load, save

REV = "1b05109f9e5c1ad06c0663519502416c30b300f8"
HASHES = ("1e37cedcc5104c0d5a9afbf8b26328a59d7005cd37c2bd08352419f5f0e03214",
          "bc48fdddc1ab4e559727ad4f1f03b0263785c1c16b7964fb885fba07e18d6a39",
          "951aa899fe2a1b64f5b40c6636372d35b9db4f0b9c922e874d4bf357db64da66")
SOURCES = ("amc_aime", "aops_forum", "cn_contest", "cn_k12", "olympiads")
TRAIN_COUNTS = dict(zip(SOURCES, (550, 1100, 1100, 1100, 1150), strict=True))
RESULT = HERE / "results" / "diversity"
SPLITS = ("mixtrain", "mixdev", "mixtest", "reserve")
TOKEN = re.compile(r"\\[a-z]+|[a-z]+|\d+|[^\w\s]", re.I)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def numeric(text):
    text = str(text or "").strip().strip("$").strip().replace(" ", "").replace("−", "-")
    frac = re.fullmatch(r"([+-]?)\\(?:d|t)?frac\{(-?\d+)\}\{([1-9]\d*)\}", text)
    if frac:
        text = f"{frac[1]}{frac[2]}/{frac[3]}"
    if len(text) > 32 or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\d+/[1-9]\d*)", text):
        return None
    return Fraction(text)


class QuestionsSeen:
    """Reject exact matches and five-token shingle Jaccard similarity of at least 0.65."""
    def __init__(self):
        self.by_shingle = defaultdict(list)
        self.lengths = []
        self.exact = set()

    def add(self, question, reject_similar=True):
        tok = tuple(TOKEN.findall(question.casefold()))
        if tok in self.exact:
            return False
        shingles = {tok[i:i + 5] for i in range(len(tok) - 4)} or {tok}
        if reject_similar:
            counts = Counter(i for sh in shingles for i in self.by_shingle.get(sh, ()))
            if any(n >= 0.65 * (len(shingles) + self.lengths[i] - n) for i, n in counts.items()):
                return False
        index = len(self.lengths)
        self.exact.add(tok)
        self.lengths.append(len(shingles))
        for sh in shingles:
            self.by_shingle[sh].append(index)
        return True


def candidates():
    base = WORK / "diversity" / "source"
    base.mkdir(parents=True, exist_ok=True)
    kept = []
    for i, expected in enumerate(HASHES):
        path = base / f"{i}.parquet"
        if not path.exists():
            url = f"https://huggingface.co/datasets/project-numina/NuminaMath-1.5/resolve/{REV}/data/train-{i:05d}-of-00003.parquet"
            tmp = path.with_suffix(".tmp")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source checksum mismatch for {path}")
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
            for j, row in enumerate(batch.to_pylist()):
                if (row["source"] not in SOURCES or row["synthetic"] or row["question_type"] != "math-word-problem"
                        or row["problem_is_valid"] != "Yes" or row["solution_is_valid"] != "Yes"):
                    continue
                text = row["problem"].strip()
                answer = numeric(row["answer"])
                if (answer is None or not 25 <= len(text) <= 2200 or
                        re.search(r"\\includegraphics|<img|\[asy\]|<image>|!\[|as shown in the (?:figure|diagram)", text, re.I)):
                    continue
                # Where the solution ends with a simple numeric box, require agreement.
                boxed = re.findall(r"\\boxed\{([+\-]?\d+(?:\.\d+)?)\}", row["solution"] or "")
                if boxed and numeric(boxed[-1]) != answer:
                    continue
                kept.append(dict(id=f"numina15-{i}-{offset+j:06}", dataset="numina", source=row["source"],
                                 question=text, gold=str(answer)))
            offset += batch.num_rows
    return kept


def main():
    known = [r for p in sorted((ROOT / "data/splits").glob("*.jsonl")) for r in read_jsonl(p)]
    known += read_jsonl(ROOT / "data/math500_test.jsonl") + read_jsonl(ROOT / "data/gsm8k_test.jsonl")
    known += load(HERE / "results/followup-questions.json.gz")
    development_ids = {r["id"] for r in load(WORK / "banks/dev.json.gz")}
    reserve = [r for r in read_jsonl(ROOT / "data/splits/math_dev.jsonl") if r["id"] not in development_ids]
    reserve_ids = {r["id"] for r in reserve}
    seen = QuestionsSeen()
    for row in known:
        if row["id"] not in reserve_ids:
            seen.add(row["question"], reject_similar=False)
    result = {k: [] for k in SPLITS}
    for row in reserve:
        if seen.add(row["question"]):
            result["reserve"].append(dict(row, source="week5_reserve"))
    pool = candidates()
    order = np.random.default_rng(75101).permutation(len(pool))
    rejected, train_source = 0, Counter()
    for i in order:
        row = pool[i]
        if len(result["mixtest"]) < 2400:
            split = "mixtest"
        elif len(result["mixdev"]) < 600:
            split = "mixdev"
        else:
            split = "mixtrain"
            if train_source[row["source"]] >= TRAIN_COUNTS[row["source"]]:
                continue
        if not seen.add(row["question"]):
            rejected += 1
            continue
        result[split].append(row)
        if split == "mixtrain":
            train_source[row["source"]] += 1
        if len(result["mixtrain"]) == 5000:
            break
    if train_source != TRAIN_COUNTS:
        raise ValueError(f"Insufficient examples by source: {train_source}")
    save(RESULT / "questions.json.gz", result)
    save(RESULT / "source.json", dict(revision=REV, shard_sha256=HASHES, seed=75101, candidates=len(pool),
         rejected_similar=rejected, reserve_before_screen=len(reserve), source_counts={
             k: dict(Counter(r["source"] for r in rows)) for k, rows in result.items()},
         questions_sha256=hashlib.sha256((RESULT / "questions.json.gz").read_bytes()).hexdigest()))
    print({k: len(v) for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
