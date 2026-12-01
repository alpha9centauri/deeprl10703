"""Lock a held-out design, then execute the frozen policy on shared test questions."""
import argparse
import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
import random
import subprocess

import joblib
import numpy as np

from collect import digest, now, reserve
from protocol import ART, CHECKPOINT, HERE, REVISIONS, ROOT, SEED, load, save, sample, sha
from common import MODAL_GPUS, read_jsonl, split_file
from modal_worker import app, Worker
from policies import decide


def confirmation_sources():
    return [HERE / name for name in ("confirm.py", "collect.py", "modal_worker.py", "protocol.py",
                                     "policies.py", "score_branches.py", "report.py")] + [
        ROOT / "scripts" / name for name in ("common.py", "score.py")]


def checkpoint_states(rows, prefixes):
    states = []
    for row in rows:
        p = prefixes[row["id"]]
        n = len(p["token_ids"])
        states.append({**row, "eligible": p["finish"] == "length" and n == CHECKPOINT,
                       "prefix": p["text"], "prefix_lp": p["logprobs"], "prefix_ids": p["token_ids"],
                       "prefix_text": p["text"], "prefix_tokens": n})
    return states


def continuation_request(row):
    return {key: row[key] for key in ("id", "question", "prefix_ids", "prefix_text", "prefix_tokens")}


def lock(args):
    reg = load(args.freeze/"freeze.json")
    if args.count < 1 or args.blocks < 1 or args.audit < 0 or args.audit > args.count:
        raise ValueError("Invalid confirmation design")
    design_path = args.freeze/"test-design.json"
    if design_path.exists() or not args.rationale.strip():
        raise ValueError("Use a new freeze and record its power/cost rationale")
    sampled = sample("test",args.count)
    dev_d = reg["paired_discordance"]
    power = {str(g):int(np.ceil(7.85*max(0,dev_d-g*g)/(.02+g)**2)) for g in (0,-.01)}
    design = {**sampled,"freeze_sha256":sha(args.freeze/"freeze.json"),"blocks":args.blocks,
              "audit_ids":sampled["ids"][:args.audit],"dev_discordance":dev_d,
              "replay_ids":sampled["ids"][:min(args.audit, 32)],
              "blind_7b_probabilities":[0, 1],
              "random_switch_probabilities_on_eligible":[0, 1] if "B" in reg["models_sha256"] else [],
              "unique_n_80pct_power_at_true_gap":power,"power_scope":"question variation only",
              "rationale":args.rationale,"locked_utc":now(),"git":subprocess.check_output(
                  ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              "source_hashes":{p.name:sha(p) for p in confirmation_sources()}}
    save(design_path,design)


def run(args):
    asyncio.run(run_block(args))


async def run_block(args):
    import modal
    design = load(args.freeze/"test-design.json")
    reg = load(args.freeze/"freeze.json")
    if sha(args.freeze/"freeze.json")!=design["freeze_sha256"] or sha(split_file("math","test"))!=design["source_sha256"]:
        raise ValueError("Frozen registry or test contents changed")
    for path in confirmation_sources():
        if path.name in design["source_hashes"] and design["source_hashes"][path.name] != sha(path):
            raise ValueError(f"Frozen runtime changed: {path}")
    if not 0<=args.block<design["blocks"] or min(args.shard,args.minutes,args.count)<=0 or args.offset<0:
        raise ValueError("Invalid execution block")
    primary=reg["primary"]
    models={}
    for f,fingerprint in reg["models_sha256"].items():
        path=args.freeze/f"{f}.joblib"
        if sha(path)!=fingerprint:
            raise ValueError("Frozen model changed")
        models[f]=joblib.load(path)
    ids=design["ids"][args.offset:args.offset+args.count]
    if len(ids)!=args.count:
        raise ValueError("Requested IDs exceed design")
    audit=set(design["audit_ids"])
    replay=set(design.get("replay_ids", []))
    by_id={r["id"]:{"id":r["id"],"question":r["question"]} for r in read_jsonl(split_file("math","test"))}
    ordered=list(ids)
    random.Random(SEED+args.block).shuffle(ordered)
    name=f"gw-test-{args.block}-{args.offset}-{args.count}"
    base=args.freeze/"test-runs"/f"b{args.block:02d}"/f"{args.offset:04d}-{args.offset+args.count:04d}"
    mp=base/"manifest.json"
    info={"design_sha256":sha(args.freeze/"test-design.json"),"block":args.block,"ids":ids,"shard":args.shard}
    if mp.is_file():
        previous=load(mp)
        if previous["settings"]!=info:
            raise ValueError("Incompatible prior block")
        if previous["status"]=="complete":
            if any(sha(base/k)!=v for k,v in previous["outputs_sha256"].items()):
                raise ValueError("Completed shard hash mismatch")
            return
    else:
        save(mp,{"settings":info,"status":"planned"})
    async with AsyncExitStack() as stack:
        usage = stack.enter_context(reserve(args.minutes, True, name))
        stack.enter_context(modal.enable_output())
        await stack.enter_async_context(app.run.aio(name=name))
        usage["app_id"]=app.app_id
        save(mp, {"settings": info, "status": "collecting", "app_id": app.app_id, "started_utc": now()})
        await app.set_tags.aio({"project":"gateway-final","split":"test","block":str(args.block)})
        workers={w:Worker.with_options(gpu=MODAL_GPUS[w],cpu=(2,4),memory=(8192,32768),scaledown_window=30)(
            worker=w,revision=rev,block=name) for w,rev in REVISIONS.items()}

        async def call(idx,w,arm,rows,tag):
            path=base/f"{tag}-{idx:03d}.json.gz"
            request=digest([info,w,arm,rows])
            if path.is_file():
                result=load(path)
                if result["request_sha256"]!=request:
                    raise ValueError("Confirmation replay mismatch")
            else:
                result=await workers[w].generate.remote.aio(rows,arm) if rows else {"answers":[],"arm":arm,"elapsed_s":0}
                if [r["id"] for r in result["answers"]]!=[r["id"] for r in rows]:
                    raise ValueError("Worker returned different IDs")
                result.update(request_sha256=request,recorded_utc=now())
                save(path,result)
            return {r["id"]:r for r in result["answers"]}

        batches = []
        for idx,s in enumerate(range(0,len(ordered),args.shard)):
            rows=[by_id[i] for i in ordered[s:s+args.shard]]
            a_choice=decide(models["A"],rows,reg["family_finalists"]["A"]["rule"])
            # For A the action is committed before any worker output is generated.
            choices={r["id"]:{"A":bool(x)} for r,x in zip(rows,a_choice)}
            want_prefix=[r for r in rows if "B" in models and (primary["family"]=="B" or r["id"] in audit)]
            prefixes=await call(idx,"medium","prefix",want_prefix,"prefix") if want_prefix else {}
            states = checkpoint_states(want_prefix, prefixes)
            if states:
                for f in ("B","masked"):
                    ch=decide(models[f],states,reg["family_finalists"][f]["rule"])
                    for r,x in zip(states,ch):
                        choices[r["id"]][f]=bool(x)
            save(base/f"decisions-{idx:03d}.json.gz",choices)
            batches.append((rows, choices, states))

        timed_rows = [by_id[i] for i in ordered if i in replay]
        timed_states = timed_rows
        if timed_rows:
            if primary["family"] == "B":
                timed_states = checkpoint_states(timed_rows, await call(0, "medium", "prefix", timed_rows, "timed-prefix"))
            actions = decide(models[primary["family"]], timed_states, primary["rule"])
            timed_choices = {row["id"]: bool(action) for row, action in zip(timed_rows, actions, strict=True)}
            save(base / "timed-decisions-000.json.gz", timed_choices)

        async def serve_worker(w, arm, choose7):
            for idx,(rows,choices,states) in enumerate(batches):
                if primary["family"]=="A":
                    selected = [r for r in rows if choices[r["id"]]["A"] == choose7]
                    await call(idx,w,"direct",selected,f"primary-{w}")
                await call(idx,w,"direct",rows,f"reference-{w}")
                if states:
                    selected=[continuation_request(r)
                              for r in states if r["eligible"] and (r["id"] in audit or choices[r["id"]]["B"]==choose7)]
                    await call(idx,w,arm,selected,arm)
                print(f"{name} completed {w} shard {idx}",flush=True)
            if timed_rows:
                selected = [r for r in timed_states if timed_choices[r["id"]] == choose7]
                if primary["family"] == "A":
                    await call(0, w, "direct", selected, f"timed-{w}")
                else:
                    await call(0, w, arm, [continuation_request(r) for r in selected if r["eligible"]], f"timed-{arm}")
                if w == "large":
                    await call(0, w, "direct", timed_rows, "timed-direct7")
        # Each worker serves one batch at a time. All checkpoint actions have already been recorded.
        async with asyncio.TaskGroup() as group:
            group.create_task(serve_worker("medium", "stay", False))
            group.create_task(serve_worker("large", "switch", True))
        save(mp,{"settings":info,"status":"complete","completed_utc":now(),"app_id":app.app_id,
                 "outputs_sha256":{p.name:sha(p) for p in sorted(base.glob("*.json.gz"))}})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="command",required=True)
    p=sub.add_parser("lock")
    p.add_argument("--freeze",type=Path,required=True)
    p.add_argument("--count",type=int,required=True)
    p.add_argument("--blocks",type=int,required=True)
    p.add_argument("--audit",type=int,required=True)
    p.add_argument("--rationale",required=True)
    p=sub.add_parser("run")
    p.add_argument("--freeze",type=Path,required=True)
    p.add_argument("--block",type=int,required=True)
    p.add_argument("--count",type=int,required=True)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--shard",type=int,default=64)
    p.add_argument("--minutes",type=int,required=True)
    args=cli.parse_args()
    (lock if args.command=="lock" else run)(args)
