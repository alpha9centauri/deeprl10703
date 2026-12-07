"""Construct the disjoint MATH follow-up from the project's pinned source corpus."""
import hashlib
import io
import json
import sys
import urllib.request

import pyarrow.parquet as pq

from data import HERE, ROOT, save

REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
SUBJECTS = ("algebra","counting_and_probability","geometry","intermediate_algebra","number_theory","prealgebra","precalculus")


def main():
    sys.path.insert(0, str(ROOT/"scripts"))
    from trunc_agreement import boxed
    normalize = lambda s: " ".join(s.split()).casefold()
    paths = [ROOT/"data/splits"/f"math_{s}.jsonl" for s in ("train","dev","test")]
    paths.append(ROOT/"data/math500_test.jsonl")
    prior = [json.loads(line) for p in paths for line in p.read_text().splitlines()]
    seen = {normalize(r["question"]) for r in prior}
    index = {r["id"]:normalize(r["question"]) for r in prior if r["id"].startswith("math-train-")}
    rows, hashes = [], {}
    total = 0
    for subject in SUBJECTS:
        url = f"https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/{REV}/{subject}/train-00000-of-00001.parquet"
        raw = urllib.request.urlopen(url,timeout=90).read()
        hashes[subject] = hashlib.sha256(raw).hexdigest()
        for i,r in enumerate(pq.read_table(io.BytesIO(raw)).to_pylist()):
            gold = boxed(r["solution"])
            if gold is None:
                continue
            qid = f"math-train-{total:05d}"
            total += 1
            text = normalize(r["problem"])
            if qid in index and text != index[qid]:
                raise ValueError("Source numbering differs from Week 5")
            if text in seen:
                continue
            seen.add(text)
            rows.append(dict(id=qid, dataset="math", question=r["problem"],gold=" ".join(gold.split()),
                             level=r["level"],subject=r["type"],source_subject=subject,source_index=i))
    dest = HERE/"results/followup-questions.json.gz"
    save(dest,rows)
    save(HERE/"results/followup-source.json",dict(revision=REV,shards=hashes,source_scoreable=total,
         n=len(rows),question_file_sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    print("Disjoint MATH follow-up questions:",len(rows))


if __name__ == "__main__":
    main()
