"""Collect immutable branch shards in an attached Modal app. Resume only identical requests."""
import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import subprocess
import time
import uuid

from protocol import ART, CHECKPOINT, CONTEXT, HERE, MAX_OUTPUT, REVISIONS, ROOT, SEED, load, save, sha
from common import MODAL_GPUS, read_jsonl, split_file
from modal_worker import app, Worker

# Both capped GPU containers, including CPU and memory, are under $4/hour at the verified rates.
CONSERVATIVE_HOURLY_USD = 5.0
COMPUTE_ALLOWANCE = 45.0
PRETEST_ALLOWANCE = 20.0


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@contextlib.contextmanager
def reserve(minutes, test, name):
    root = ART / "accounting"
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = [load(p) for p in root.glob("*.json")]
        total = sum(e["bound_usd"] for e in previous)
        pretest = sum(e["bound_usd"] for e in previous if not e["test"])
        # Allow two extra minutes per launch for shutdown and billing granularity.
        bound = (minutes + 2)*CONSERVATIVE_HOURLY_USD/60
        if total+bound > COMPUTE_ALLOWANCE or (not test and pretest+bound > PRETEST_ALLOWANCE):
            raise ValueError("This launch exceeds the project's remaining compute reservation")
        path = root / (uuid.uuid4().hex+".json")
        entry = {"name": name, "test": test, "started_utc": now(), "status": "reserved",
                 "bound_usd": bound, "minutes": minutes, "hourly_bound_usd": CONSERVATIVE_HOURLY_USD}
        save(path, entry)
        start = time.monotonic()
        def expired(*_):
            raise TimeoutError("Launch wall time reservation elapsed")
        old = signal.signal(signal.SIGALRM, expired)
        signal.alarm(minutes*60)
        try:
            yield entry
        except BaseException:
            entry.update(status="interrupted", ended_utc=now())
            save(path, entry)
            raise
        else:
            elapsed = time.monotonic()-start
            entry.update(status="closed", ended_utc=now(), elapsed_s=elapsed,
                         bound_usd=min(bound, (elapsed+120)*CONSERVATIVE_HOURLY_USD/3600))
            save(path, entry)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train","dev","test"], required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--shard", type=int, default=50)
    parser.add_argument("--minutes", type=int, default=20)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    if min(args.count, args.shard, args.minutes) <= 0 or min(args.offset, args.block) < 0:
        parser.error("Invalid sample, block or timeout")
    ids_file = ART / f"{args.split}-ids.json"
    plan = load(ids_file)
    src = split_file("math", args.split)
    if plan["source_sha256"] != sha(src) or plan["split"] != args.split:
        raise ValueError("Split input changed")
    ids = plan["ids"][args.offset:args.offset+args.count]
    if len(ids) != args.count or len(set(ids)) != len(ids):
        raise ValueError("Incomplete or duplicate ID selection")
    if args.split == "test":
        raise ValueError("Use the frozen live-policy runner for test confirmation")
    if args.restart and args.split == "dev" and args.offset + args.count > 100:
        raise ValueError("Dev restart audit is limited to the first 100 preregistered IDs")
    bank = {r["id"]: {"id":r["id"],"question":r["question"]} for r in read_jsonl(src)}
    base = ART/"runs"/f"{args.split}-b{args.block:02d}"/f"{args.offset:04d}-{args.offset+args.count:04d}"
    base.mkdir(parents=True, exist_ok=True)
    sources = {p.name:sha(p) for p in [HERE/"modal_worker.py", HERE/"collect.py", HERE/"protocol.py", ROOT/"scripts/common.py"]}
    identity = {"ids_file":sha(ids_file),"ids":ids,"input_sha256":sha(src),"block":args.block,
                "split":args.split,"source_sha256":sources,"revisions":REVISIONS,"seed":SEED,
                "checkpoint":CHECKPOINT,"output_limit":MAX_OUTPUT,"context_limit":CONTEXT,
                "shard":args.shard,"restart":args.restart,"weights":{"medium":2,"large":5}}
    manifest_path = base/"manifest.json"
    if manifest_path.exists():
        manifest = load(manifest_path)
        if manifest["settings"] != identity:
            raise ValueError("Existing run has different settings")
        if manifest["status"] == "complete":
            for filename,filehash in manifest["outputs_sha256"].items():
                if sha(base/filename) != filehash:
                    raise ValueError(f"Corrupt output: {filename}")
            print("Complete run already exists:", base)
            return
    else:
        manifest = {"settings":identity, "status":"planned","git":subprocess.check_output(
            ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(), "created_utc":now()}
        save(manifest_path, manifest)
    from modal import enable_output
    ordered = list(ids)
    random.Random(SEED+args.block).shuffle(ordered)
    name = f"gw-{args.split}-{args.block}-{args.offset}-{args.count}"
    with reserve(args.minutes, False, name) as usage, enable_output(), app.run(name=name):
        usage["app_id"] = app.app_id
        app.set_tags({"project":"gateway-final","split":args.split,"block":str(args.block)})
        manifest.update(status="collecting", app_id=app.app_id)
        save(manifest_path, manifest)
        workers = {w: Worker.with_options(gpu=MODAL_GPUS[w],cpu=(2,4),memory=(8192,32768))(
            worker=w, revision=rev, block=name) for w,rev in REVISIONS.items()}
        stages = [("medium","direct"),("medium","prefix"),("medium","stay"),
                  ("large","direct"),("large","switch")]
        if args.restart:
            stages.append(("large","restart"))
        for w, arm in stages:
            for s in range(0,len(ordered),args.shard):
                index = s//args.shard
                path = base/f"{w}-{arm}-{index:03d}.json.gz"
                batch = [bank[i].copy() for i in ordered[s:s+args.shard]]
                if arm in ("stay","switch","restart"):
                    prefixes = load(base/f"medium-prefix-{index:03d}.json.gz")["answers"]
                    if [p["id"] for p in prefixes] != [r["id"] for r in batch]:
                        raise ValueError("Prefix ID mismatch")
                    batch = [{**row,"prefix_ids":p["token_ids"],"prefix_text":p["text"],
                              "prefix_tokens":len(p["token_ids"])} for row,p in zip(batch,prefixes)
                             if p["finish"] == "length" and len(p["token_ids"]) == CHECKPOINT]
                request_hash = digest([identity,w,arm,batch])
                if path.exists():
                    if load(path)["request_sha256"] != request_hash:
                        raise ValueError(f"Shard provenance mismatch: {path}")
                    continue
                result = workers[w].generate.remote(batch,arm) if batch else {"answers":[],"arm":arm,"elapsed_s":0}
                if [r["id"] for r in result["answers"]] != [r["id"] for r in batch]:
                    raise ValueError("Worker response IDs changed")
                result.update(request_sha256=request_hash, recorded_utc=now())
                save(path,result)
                print(f"{name} {w}/{arm} shard {index}: {len(batch)} answers, {result['elapsed_s']:.1f}s",flush=True)
        manifest.update(status="complete",completed_utc=now(),
                        outputs_sha256={p.name:sha(p) for p in sorted(base.glob("*.json.gz"))})
        save(manifest_path,manifest)


if __name__ == "__main__":
    main()
