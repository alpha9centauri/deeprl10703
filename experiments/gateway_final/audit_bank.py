"""Check token and ID coverage, summarize serving costs, and compare repeated launches."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protocol import load, save, sha
from score_branches import arrays


def audit_bank(path):
    manifest = load(path / "manifest.json")
    summary = load(path / "summary.json")
    if manifest["status"] != "complete" or summary["manifest_sha256"] != sha(path / "manifest.json"):
        raise ValueError(f"Expected a complete, scored bank at {path}")
    settings = manifest["settings"]
    rows = load(path / "scored.json.gz")
    if [row["id"] for row in rows] != settings["ids"]:
        raise ValueError("Scored IDs differ from the registered sample")
    ids = set(settings["ids"])
    eligible = {row["id"] for row in rows if row["eligible"]}
    expected = {"medium-direct": ids, "medium-prefix": ids, "large-direct": ids,
                "medium-stay": eligible, "large-switch": eligible}
    if settings["restart"]:
        expected["large-restart"] = eligible
    observed = defaultdict(set)
    stats = defaultdict(Counter)
    containers = {}
    direct_tokens, restart_records = {}, {}
    for name, fingerprint in manifest["outputs_sha256"].items():
        shard = path / name
        if sha(shard) != fingerprint:
            raise ValueError(f"Hash mismatch for {shard}")
        batch = load(shard)
        tag = name.rsplit("-", 1)[0]
        counts = stats[tag]
        counts["generation_seconds"] += batch["elapsed_s"]
        if batch["answers"]:
            info = batch["provenance"]
            containers[info["container"]] = info
            counts["nonempty_calls"] += 1
        for answer in batch["answers"]:
            i = answer["id"]
            if i in observed[tag]:
                raise ValueError(f"Duplicate {i} in {tag}")
            observed[tag].add(i)
            n = len(answer["token_ids"])
            used = settings["checkpoint"] if tag in ("medium-stay", "large-switch", "large-restart") else 0
            expected_cap = min(settings["context_limit"] - answer["input_tokens"],
                               settings["checkpoint"] if tag == "medium-prefix" else settings["output_limit"] - used)
            if answer["limit"] != expected_cap or n > expected_cap or answer["finish"] not in ("length", "stop"):
                raise ValueError(f"Unexpected token limit or finish reason for {i} in {tag}")
            counts["answers"] += 1
            counts["input_tokens"] += answer["input_tokens"]
            counts["output_tokens"] += n
            counts["finished_" + answer["finish"]] += 1
            if settings["restart"] and i in eligible:
                if tag == "large-direct":
                    direct_tokens[i] = answer["token_ids"]
                elif tag == "large-restart":
                    restart_records[i] = (expected_cap, answer["token_ids"])
    if set(stats) != set(expected) or any(observed[tag] != wanted for tag, wanted in expected.items()):
        raise ValueError("Raw arm coverage differs from the scheduled and eligible IDs")
    notes = {arm: dict(Counter(row["arms"][arm]["score_note"] or "scored" for row in rows))
             for arm in rows[0]["arms"]}
    report = {"app_id": manifest["app_id"], "manifest_sha256": summary["manifest_sha256"],
              "scored_sha256": sha(path / "scored.json.gz"), "ids": len(ids), "eligible": len(eligible),
              "early_stops": stats["medium-prefix"]["finished_stop"],
              "stay_matches_direct_tokens": sum(row["stay_exact_match"] for row in rows),
              "score_notes": notes, "resources_by_arm": stats, "containers": containers}
    if settings["restart"]:
        report["capped_direct7_replay"] = {
            "eligible": len(eligible),
            "direct7_exceeds_restart_cap": sum(len(direct_tokens[i]) > cap for i, (cap, _) in restart_records.items()),
            "exact_token_matches_to_live_restart": sum(direct_tokens[i][:cap] == tokens
                                                       for i, (cap, tokens) in restart_records.items()),
        }
    return settings, rows, report


def compare(first, repeat):
    cfg, rows, audit = first
    other_cfg, other_rows, other_audit = repeat
    if cfg["block"] == other_cfg["block"] or audit["app_id"] == other_audit["app_id"]:
        raise ValueError("Repeat measurements require independent launch blocks")
    if {k: v for k, v in cfg.items() if k != "block"} != {k: v for k, v in other_cfg.items() if k != "block"}:
        raise ValueError("Repeat measurements must use identical questions and serving settings")
    deltas = {}
    for arm in rows[0]["arms"]:
        before, after = arrays(rows, arm), arrays(other_rows, arm)
        delta = after - before
        deltas[arm] = {"accuracy_change": float(delta[0].mean()),
                       "mean_weighted_cost_change": float(delta[1].mean()),
                       "correctness_disagreements": int(np.count_nonzero(delta[0]))}
    return deltas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first = audit_bank(args.directory)
    result = {"first": first[2]}
    if args.repeat:
        repeated = audit_bank(args.repeat)
        result.update(repeat=repeated[2], repeat_minus_first=compare(first, repeated))
    save(args.output, result)
