"""Summarize gateway runs and score saved, real generations with the existing scorer."""
import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from common import read_jsonl, write_jsonl
from gateway import MODELS, WEIGHTS


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def summarize(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = read_jsonl(directory / "raw.jsonl")
    events = read_jsonl(directory / "events.jsonl")
    if [r["id"] for r in rows] != manifest["ids"]:
        raise ValueError("raw output must retain every scheduled ID in manifest order")
    decisions = [e for e in events if e["event"] == "decision" and e["kind"] == "router"]
    times = [e["router_wall_s"] for e in decisions]
    segments = [e for e in events if e["event"] == "segment"]
    transitions = Counter(f"{e['prior_worker']}->{e['worker']}" for e in segments
                          if e["prior_worker"] and e["prior_worker"] != e["worker"] and not e["validation_error"])
    n = len(rows)
    costs = [r["worker_cost"] for r in rows]
    summary = {
        "synthetic": manifest["synthetic"], "run_status": manifest["status"], "n_scheduled": n,
        "token_unit": manifest.get("token_unit"),
        "n_failed": sum(r["status"] == "failed" for r in rows),
        "n_cost_incomplete": sum(not r["accounting_complete"] for r in rows),
        "cost_is_lower_bound": any(not r["accounting_complete"] for r in rows),
        "mean_worker_cost": statistics.mean(costs), "p95_worker_cost": percentile(costs, .95),
        "tokens_by_worker": {w: sum(r["tokens_by_worker"][w] for r in rows) for w in MODELS},
        "cost_weights": WEIGHTS,
        "stop_reasons": dict(Counter(r["stop_reason"] for r in rows)),
        "eos_rate": sum(r["stop_reason"] == "eos" for r in rows) / n,
        "capped_rate": sum(r["stop_reason"] in ("budget_limit", "context_limit", "token_limit", "no_legal_worker") for r in rows) / n,
        "router_calls": len(decisions),
        "fallback_rate": sum(e["fallback"] is not None for e in decisions) / len(decisions) if decisions else 0,
        "selected_workers": dict(Counter(e["selected_worker"] for e in decisions)),
        "transitions": dict(transitions), "mean_switches": statistics.mean(r["switches"] for r in rows),
        "router_p50_wall_s": percentile(times, .5), "router_p95_wall_s": percentile(times, .95),
        "worker_loads": sum(e["event"] == "load" for e in events),
        "worker_load_wall_s": sum(e["wall_s"] for e in events if e["event"] == "load"),
        "worker_unload_wall_s": sum(e["wall_s"] for e in events if e["event"] == "unload"),
        "generation_wall_s": sum(e["generation_wall_s"] for e in events if e["event"] == "batch_end"),
        "repeated_input_tokens": sum(e["input_tokens"] for e in events if e["event"] == "batch_end"),
        "memory": next((e for e in reversed(events) if e["event"] == "memory"), None),
        "wall_s": manifest.get("wall_s"), "timing_scope": manifest["timing_scope"],
        "accuracy": None,
    }
    scored_path = directory / "scored.jsonl"
    if scored_path.exists():
        if manifest["synthetic"]:
            raise ValueError("synthetic runs cannot contain accuracy scores")
        scored = read_jsonl(scored_path)
        if [r["id"] for r in scored] != manifest["ids"]:
            raise ValueError("scoring must retain every scheduled ID")
        summary["accuracy"] = sum(r["correct"] for r in scored) / n
    return summary


def score_saved(directory, input_path):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["synthetic"]:
        raise ValueError("mock GPU outputs are synthetic; accuracy scoring is disabled")
    if manifest["status"] not in ("completed", "failed"):
        raise ValueError("score only after generation has terminated")
    if (directory / "scored.jsonl").exists():
        raise FileExistsError("scored.jsonl already exists")
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != manifest["input_sha256"]:
        raise ValueError("scoring input does not match the recorded input hash")
    by_id = {row["id"]: row for row in read_jsonl(input_path)}
    raw = read_jsonl(directory / "raw.jsonl")
    if [r["id"] for r in raw] != manifest["ids"]:
        raise ValueError("raw output does not contain all scheduled questions")
    from score import score_one
    scored = []
    for row in raw:
        source = by_id[row["id"]]
        correct, note = score_one(source["gold"], row["full_answer"])
        if row["status"] == "failed":
            correct, note = False, "execution_failure: " + row["stop_reason"]
        scored.append({**row, "gold": source["gold"], "dataset": source.get("dataset"),
                       "level": source.get("level"), "subject": source.get("subject"),
                       "correct": correct, "score_note": note})
    write_jsonl(directory / "scored.jsonl", scored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--score-input", type=Path, help="original split; gold is read only at this stage")
    args = parser.parse_args()
    if args.score_input:
        score_saved(args.run_dir, args.score_input)
    result = summarize(args.run_dir)
    from run_gateway import write_json
    write_json(args.run_dir / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
