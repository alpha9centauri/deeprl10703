"""Run experiment (2), fixed-worker controls, and the initial-only ablation."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import signal
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from common import INSTRUCTION, ROOT, read_jsonl, write_jsonl
from gateway import (
    CONFIDENCE_FIELDS,
    MODELS,
    ROUTER_FIELDS,
    ROUTER_INSTRUCTION,
    ROUTER_MODEL,
    WEIGHTS,
    ConfidenceRouter,
    Config,
    Episode,
    LayaRouter,
    MockRouter,
    choice_question,
)
from gateway_workers import RemotePool, Tokenizers, WorkerError, WorkerPool


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


class Recorder:
    def __init__(self, directory, episodes, synthetic):
        self.directory, self.episodes, self.synthetic = directory, episodes, synthetic
        self.started = time.perf_counter()
        self.stream = (directory / "events.jsonl").open("x")

    def emit(self, event):
        self.stream.write(json.dumps({"elapsed_s": time.perf_counter() - self.started,
                                      "synthetic": self.synthetic, **event}, ensure_ascii=False) + "\n")
        self.stream.flush()

    def snapshot(self):
        write_jsonl(self.directory / "raw.jsonl", [e.record(self.synthetic) for e in self.episodes])


def candidates(episode, config, tokenizers):
    workers = list(config.workers)
    if config.mode == "fixed":
        workers = [config.fixed_worker]
    elif config.mode == "initial" and episode.current_worker:
        workers = [episode.current_worker]
    elif config.initial_worker and episode.current_worker is None:
        workers = [config.initial_worker]
    if config.upward_only and episode.current_worker:
        rank = list(MODELS).index(episode.current_worker)
        workers = [w for w in workers if list(MODELS).index(w) >= rank]
    result = {}
    for worker in workers:
        if config.budget - episode.cost < WEIGHTS[worker]:
            continue
        if worker == episode.current_worker:
            prompt_ids = episode.continuation_ids
        else:
            _, prompt_ids = tokenizers.prompt(worker, episode.question, episode.prefix)
        limits = {"checkpoint": config.chunk_tokens,
                  "token_limit": config.max_tokens - episode.generated_tokens,
                  "context_limit": config.context_tokens - len(prompt_ids),
                  "budget_limit": (config.budget - episode.cost) // WEIGHTS[worker]}
        cap = min(limits.values())
        if cap > 0:
            result[worker] = {
                "id": episode.id, "question": episode.question, "prefix": episode.prefix,
                "prompt_ids": prompt_ids, "max_tokens": cap,
                "cap_reasons": [key for key, value in limits.items() if value == cap and key != "checkpoint"],
            }
    return result


def run_episodes(episodes, config, router, tokenizers, pool, recorder):
    batch_size = config.batch_size
    round_index = 0
    while any(e.status == "running" for e in episodes):
        groups = defaultdict(list)
        for episode in episodes:
            if episode.status != "running":
                continue
            started = time.perf_counter()
            possible = candidates(episode, config, tokenizers)
            tokenization_s = time.perf_counter() - started
            if not possible:
                episode.finish("no_legal_worker")
                recorder.emit({"event": "termination", "id": episode.id, "reason": episode.stop_reason})
                continue
            state = episode.router_state(possible, config,
                                         router.fields if router else ROUTER_FIELDS)
            fallback = None
            metadata = {}
            proposed = None
            wall = cpu = 0.0
            if config.mode == "fixed":
                selected, kind = config.fixed_worker, "fixed"
            elif config.mode == "initial" and episode.current_worker:
                selected, kind = episode.current_worker, "initial_stay"
            elif config.initial_worker and episode.current_worker is None:
                selected, kind = config.initial_worker, "forced_initial"
            else:
                kind = "router"
                episode.decisions += 1
                start_wall, start_cpu = time.perf_counter(), time.process_time()
                try:
                    proposed, metadata = router.choose(state)
                    if proposed not in possible:
                        raise ValueError(f"invalid or masked choice: {proposed!r}")
                    selected = proposed
                except Exception as exc:  # noqa: BLE001 -- the specified controller failure fallback
                    fallback = f"{type(exc).__name__}: {exc}"
                    selected = (episode.current_worker if episode.current_worker in possible
                                else min(possible, key=WEIGHTS.__getitem__))
                    episode.fallbacks += 1
                wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
            recorder.emit({"event": "decision", "id": episode.id, "round": round_index,
                           "kind": kind, "state": state, "proposed_worker": proposed,
                           "selected_worker": selected, "fallback": fallback, "router_metadata": metadata,
                           "router_wall_s": wall, "router_cpu_s": cpu, "tokenization_wall_s": tokenization_s})
            groups[selected].append((episode, possible[selected], time.perf_counter()))
        recorder.snapshot()
        # Reuse a resident engine first. With one episode, every stay avoids a load.
        order = sorted(groups, key=lambda w: (w != pool.worker, list(config.workers).index(w)))
        for worker in order:
            pool.activate(worker)
            pending = groups[worker]
            offset = 0
            while offset < len(pending):
                batch = pending[offset:offset + batch_size]
                offset += len(batch)
                started = time.perf_counter()
                for episode, _, _ in batch:
                    # If the process dies mid-call, raw.jsonl admits unobserved output cost.
                    episode.accounting_complete = False
                recorder.emit({"event": "batch_start", "worker": worker,
                               "ids": [e.id for e, _, _ in batch],
                               "queue_wall_s": {e.id: started - queued for e, _, queued in batch}})
                recorder.snapshot()
                try:
                    result = pool.generate([r for _, r, _ in batch])
                except WorkerError as exc:
                    for episode, _, _ in batch:
                        episode.finish("worker_error", failed=True)
                    recorder.emit({"event": "worker_error", "worker": worker,
                                   "ids": [e.id for e, _, _ in batch], "error": str(exc),
                                   "phase": exc.phase, "oom": exc.oom, "unobserved_cost": True})
                    recorder.snapshot()
                    pool.unload()
                    if not exc.oom or len(batch) == 1:
                        raise
                    # Never retry a trajectory whose failed attempt has unknown token cost.
                    # Smaller batches apply only to untouched questions.
                    batch_size = max(1, len(batch) // 2)
                    recorder.emit({"event": "batch_reduced", "batch_size": batch_size})
                    if offset < len(pending):
                        pool.activate(worker)
                    continue
                recorder.emit({"event": "batch_end", "worker": worker,
                               "ids": [e.id for e, _, _ in batch],
                               "generation_wall_s": result["generation_wall_s"],
                               "rpc_wall_s": time.perf_counter() - started,
                               "input_tokens": sum(len(r["prompt_ids"]) for _, r, _ in batch)})
                for (episode, request, _), output in zip(batch, result["outputs"]):
                    prior_worker = episode.current_worker
                    count = len(output["token_ids"])
                    episode.tokens_by_worker[worker] += count
                    episode.accounting_complete = True
                    episode.segments += 1
                    episode.observe(output.get("logprobs") or [])
                    error = None
                    try:
                        if count > request["max_tokens"]:
                            raise ValueError("worker exceeded the requested output cap")
                        if output["finish_reason"] not in ("stop", "length"):
                            raise ValueError(f"unexpected finish reason: {output['finish_reason']}")
                        if output["finish_reason"] == "length" and count != request["max_tokens"]:
                            raise ValueError("worker stopped before its cap without EOS")
                        tokenizers.validate_output(worker, request["prompt_ids"], output)
                    except (ValueError, TypeError) as exc:
                        error = str(exc)
                        episode.finish("continuation_error", failed=True)
                    else:
                        episode.prefix += output["text"]
                        episode.continuation_ids = request["prompt_ids"] + output["token_ids"]
                        episode.current_worker = worker
                        episode.switches += int(prior_worker is not None and prior_worker != worker)
                        if output["finish_reason"] == "stop":
                            episode.finish("eos")
                        elif request["max_tokens"] < config.chunk_tokens:
                            episode.finish(request["cap_reasons"][0])
                        elif episode.generated_tokens >= config.max_tokens:
                            episode.finish("token_limit")
                        elif len(episode.continuation_ids) >= config.context_tokens:
                            episode.finish("context_limit")
                        elif episode.cost >= config.budget:
                            episode.finish("budget_limit")
                    recorder.emit({"event": "segment", "id": episode.id, "round": round_index,
                                   "worker": worker, "prior_worker": prior_worker,
                                   "request": request, "output": output, "validation_error": error,
                                   "worker_cost": episode.cost, "status": episode.status,
                                   "stop_reason": episode.stop_reason})
                recorder.snapshot()
        round_index += 1


def select_rows(rows, limit, seed, ids_file=None):
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or any(not isinstance(k, str) for k in by_id):
        raise ValueError("input IDs must be unique strings")
    if ids_file:
        ids = json.loads(ids_file.read_text())
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("IDs file must contain a JSON array of unique strings")
        missing = set(ids) - by_id.keys()
        if missing:
            raise ValueError(f"IDs file contains {len(missing)} IDs outside this input")
        return [by_id[i] for i in ids]
    if limit is None:
        return rows
    if limit <= 0 or limit > len(rows):
        raise ValueError("limit must be positive and no larger than the input")
    rng = random.Random(seed)
    strata = defaultdict(list)
    for row in rows:
        strata[(str(row.get("dataset")), str(row.get("level")), str(row.get("subject")))].append(row)
    quotas = {s: limit * len(group) // len(rows) for s, group in strata.items()}
    order = sorted(strata, key=lambda s: (-(limit * len(strata[s]) % len(rows)), s))
    for s in order[:limit - sum(quotas.values())]:
        quotas[s] += 1
    chosen = [r for s in sorted(strata) for r in rng.sample(strata[s], quotas[s])]
    return sorted(chosen, key=lambda r: r["id"])


def provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    versions = {}
    for name in ("torch", "vllm", "transformers", "laya", "math-verify", "nvidia-ml-py"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    sources = [Path(__file__), *Path(__file__).parent.glob("gateway*.py"),
               Path(__file__).parent / "common.py", Path(__file__).parent / "score.py"]
    return {"git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "python": sys.version, "packages": versions,
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory; refuses overwrite")
    parser.add_argument("--backend", choices=("mock", "vllm", "remote"), required=True)
    parser.add_argument("--worker-url", action="append", metavar="NAME=URL", default=[],
                        help="remote backend: one per worker, e.g. small=https://... "
                             "Defaults to the HANDOFF_WORKER_URLS env var (JSON).")
    parser.add_argument("--remote-concurrency", type=int, default=16,
                        help="remote backend: in-flight requests per worker")
    parser.add_argument("--mode", choices=("checkpoint", "initial", "fixed"), default="checkpoint")
    parser.add_argument("--workers", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--fixed-worker", choices=MODELS, default="small")
    parser.add_argument("--initial-worker", choices=MODELS)
    parser.add_argument("--upward-only", action="store_true")
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--limit", type=int)
    sample.add_argument("--ids-file", type=Path, help="reuse ids.json from a previous condition")
    for flag, default in (("budget", 2048), ("chunk-tokens", 256), ("max-tokens", 2048),
                          ("context-tokens", 4096), ("batch-size", 4), ("seed", 10703)):
        parser.add_argument("--" + flag, type=int, default=default)
    parser.add_argument("--gpu-device", type=int, help="physical GPU index, required with vllm")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--worker-timeout-s", type=float, default=900)
    parser.add_argument("--router-max-tokens", type=int, default=8192)
    parser.add_argument("--revisions", type=Path, help="JSON map of worker/router names to HF revisions")
    parser.add_argument("--mock-route-sequence", default="small,medium,large,small,large,medium,small")
    parser.add_argument("--router", default="laya", choices=("laya", "confidence"),
                        help="which controller drives the routing modes")
    parser.add_argument("--confidence-threshold", type=float,
                        help="mean segment logprob below which --router confidence "
                             "escalates; tune_confidence.py picks it on train")
    parser.add_argument("--confidence-return-threshold", type=float,
                        help="mean segment logprob at or above which --router confidence "
                             "steps back down a worker; omitted, it never de-escalates")
    parser.add_argument("--start-worker", choices=MODELS,
                        help="worker the routing modes open on; defaults to the cheapest")
    parser.add_argument("--scripted-router", action="store_true",
                        help="drive --mock-route-sequence against real workers, for "
                             "exercising switches without the decision model")
    parser.add_argument("--mock-eos-after", type=int, default=768)
    parser.add_argument("--mock-gpu-mib", type=int, default=24576)
    parser.add_argument("--mock-fail-worker", choices=MODELS)
    args = parser.parse_args()
    if not 0 < args.gpu_memory_utilization < 1 or args.worker_timeout_s <= 0:
        parser.error("invalid GPU utilization or worker timeout")
    if not 256 < args.router_max_tokens <= 8192 or min(args.mock_eos_after, args.mock_gpu_mib) <= 0:
        parser.error("invalid router context or mock limits")
    if args.backend == "vllm" and (args.gpu_device is None or args.gpu_device < 0 or
                                    os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu_device)):
        parser.error("vllm requires --gpu-device N and CUDA_VISIBLE_DEVICES=N (one explicitly selected GPU)")
    if args.scripted_router and args.mode == "fixed":
        parser.error("--scripted-router needs a routing mode; --mode fixed makes no decisions")
    if args.router == "confidence" and args.confidence_threshold is None:
        parser.error("--router confidence needs --confidence-threshold")
    if args.confidence_return_threshold is not None and args.router != "confidence":
        parser.error("--confidence-return-threshold only applies to --router confidence")
    if args.start_worker is not None and args.start_worker not in args.workers:
        parser.error("--start-worker must name a worker on the roster")
    args.worker_urls = dict(pair.split("=", 1) for pair in args.worker_url)
    if args.backend == "remote":
        if not args.worker_urls:
            args.worker_urls = json.loads(os.environ.get("HANDOFF_WORKER_URLS", "{}"))
        missing = [w for w in args.workers if w not in args.worker_urls]
        if missing or args.remote_concurrency < 1:
            parser.error(f"remote requires --worker-url for every worker (missing "
                         f"{missing}) and --remote-concurrency >= 1")
    return args


def main():
    args = parse_args()
    config = Config(**{key: (tuple(args.workers) if key == "workers" else getattr(args, key))
                       for key in Config.__dataclass_fields__})
    rows = select_rows(read_jsonl(args.input), args.limit, args.seed, args.ids_file)
    if not rows or any(not isinstance(r.get("question"), str) or not r["question"] for r in rows):
        raise ValueError("select at least one question, with nonempty question text")
    episodes = [Episode(r["id"], r["question"]) for r in rows]
    # the mock backend is scripted by default, so lifecycle drills need no controller;
    # asking for a controller by name drives it on synthetic logprobs instead, which
    # is how the confidence router is exercised without a GPU. A real backend is
    # scripted only when asked, which is how stage 0 checks switches.
    scripted = args.scripted_router or (args.backend == "mock" and args.router == "laya")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    recorder = Recorder(args.output_dir, episodes, args.backend == "mock")
    recorder.snapshot()
    write_json(args.output_dir / "ids.json", [e.id for e in episodes])
    manifest = {
        "schema_version": 1, "status": "initializing", "synthetic": args.backend == "mock",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "token_unit": "mock_character" if args.backend == "mock" else "model_token",
        "config": asdict(config), "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "input_path": str(args.input.resolve()), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "ids": [e.id for e in episodes], "provenance": provenance(),
        "models": {w: MODELS[w] for w in config.workers}, "weights": WEIGHTS,
        "router": "none" if config.mode == "fixed" else ("scripted" if scripted else args.router),
        "router_model": (ROUTER_MODEL if config.mode != "fixed" and not scripted
                         and args.router == "laya" else None),
        "route_sequence": args.mock_route_sequence if scripted and config.mode != "fixed" else None,
        "router_device": "cpu", "router_instruction": ROUTER_INSTRUCTION,
        "router_fields": (CONFIDENCE_FIELDS if args.router == "confidence" and not scripted
                          and config.mode != "fixed" else ROUTER_FIELDS),
        "choice_schema": choice_question(config.workers),
        "worker_instruction": INSTRUCTION, "precision": "synthetic" if args.backend == "mock" else "bfloat16",
        "decoding": {"temperature": 0, "generation_config": "vllm", "skip_special_tokens": True},
        "execution": "offline_rounds",
        # remote wall time includes queueing and cold starts, so it is not the same
        # measurement as the in-process backend's
        "timing_scope": {"mock": "mock_host_only", "vllm": "offline_measured",
                         "remote": "remote_wall_includes_queue_and_cold_start"}[args.backend],
        "cost_scope": "weighted emitted worker tokens; excludes controller, prefill, and loading",
    }
    write_json(args.output_dir / "manifest.json", manifest)
    pool = None
    error = None
    start = time.perf_counter()

    def terminate_run(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    previous_sigterm = signal.signal(signal.SIGTERM, terminate_run)
    try:
        requested = json.loads(args.revisions.read_text()) if args.revisions else {}
        if args.backend == "mock":
            revisions = {w: "synthetic-v1" for w in (*config.workers, "router")}
        else:
            from huggingface_hub import HfApi
            model_ids = dict(manifest["models"])
            if config.mode != "fixed" and not scripted and args.router == "laya":
                model_ids["router"] = ROUTER_MODEL
            revisions = {w: HfApi().model_info(model, revision=requested.get(w, "main")).sha
                         for w, model in model_ids.items()}
        manifest["resolved_revisions"] = revisions
        write_json(args.output_dir / "revisions.json", revisions)
        write_json(args.output_dir / "manifest.json", manifest)
        before = time.perf_counter()
        tokenizers = Tokenizers(args.backend, revisions, config.workers)
        recorder.emit({"event": "tokenizer_load", "wall_s": time.perf_counter() - before})
        router = None
        before = time.perf_counter()
        if config.mode != "fixed":
            if scripted:
                router = MockRouter(args.mock_route_sequence.split(","), config.chunk_tokens)
            elif args.router == "confidence":
                router = ConfidenceRouter(args.confidence_threshold, config.workers,
                                          args.confidence_return_threshold,
                                          args.start_worker)
            else:
                router = LayaRouter(revisions["router"], args.router_max_tokens)
        recorder.emit({"event": "router_load", "wall_s": time.perf_counter() - before})
        settings = {**vars(args), "revisions": revisions}
        pool = (RemotePool if args.backend == "remote" else WorkerPool)(settings, recorder.emit)
        manifest["status"] = "running"
        write_json(args.output_dir / "manifest.json", manifest)
        run_episodes(episodes, config, router, tokenizers, pool, recorder)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 -- finalize every scheduled question on run failure
        error = f"{type(exc).__name__}: {exc}"
        recorder.emit({"event": "run_error", "error": error})
    finally:
        if pool:
            try:
                pool.close()
            except Exception as exc:  # noqa: BLE001 -- persist a failed cleanup without losing raw outputs
                error = error or f"cleanup: {type(exc).__name__}: {exc}"
                recorder.emit({"event": "cleanup_error", "error": str(exc)})
        for episode in episodes:
            if episode.status == "running":
                episode.finish("run_aborted", failed=True)
        recorder.snapshot()
        recorder.stream.close()
        manifest.update(status="failed" if error or any(e.status == "failed" for e in episodes) else "completed",
                        error=error, wall_s=time.perf_counter() - start)
        write_json(args.output_dir / "manifest.json", manifest)
        signal.signal(signal.SIGTERM, previous_sigterm)
    from gateway_summary import summarize
    summary = summarize(args.output_dir)
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), **summary}, indent=2))
    return 2 if manifest["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
