"""Check the 256-token handoff against archived 3B output IDs on development questions."""
from collections import Counter
from importlib.metadata import version

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from protocol import ART, CHECKPOINT, REVISIONS, ROOT, save, sha
from common import MODELS, read_jsonl


def audit():
    source = ROOT / "results/raw/medium-math-dev.jsonl"
    paths = {w: hf_hub_download(MODELS[w], "tokenizer.json", revision=rev, token=False)
             for w, rev in REVISIONS.items()}
    small, large = (Tokenizer.from_file(paths[w]) for w in ("medium", "large"))
    rows = read_jsonl(source)
    counts = Counter()
    failures = []
    for row in rows:
        ids = row["gen_token_ids"]
        if row["gen_tokens"] != len(ids) or row["split"] != "dev" or row["model"] != MODELS["medium"]:
            raise ValueError(f"Unexpected archived row {row['id']}")
        if len(ids) <= CHECKPOINT:
            continue
        counts["past_checkpoint"] += 1
        prefix = small.decode(ids[:CHECKPOINT])
        text = row["prompt"] + prefix
        encoded = large.encode(text, add_special_tokens=False).ids
        checks = {
            "prefix_matches_archived_output": row["output"].startswith(prefix),
            "exact_7b_text_round_trip": large.decode(encoded, skip_special_tokens=False) == text,
        }
        for name, passed in checks.items():
            counts[name] += int(passed)
            if not passed:
                failures.append({"id": row["id"], "failed_check": name})
    return {"n": len(rows), "checkpoint": CHECKPOINT, "counts": dict(counts), "failures": failures,
            "source_sha256": sha(source), "revisions": REVISIONS, "tokenizers_version": version("tokenizers"),
            "tokenizer_json_sha256": {w: sha(path) for w, path in paths.items()}}


if __name__ == "__main__":
    save(ART / "archived-prefix-audit.json", audit())
