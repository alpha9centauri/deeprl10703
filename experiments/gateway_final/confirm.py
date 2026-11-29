"""Lock a held-out design, then execute the frozen policy on shared test questions."""
import argparse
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
              "unique_n_80pct_power_at_true_gap":power,"power_scope":"question variation only",
              "rationale":args.rationale,"locked_utc":now(),"git":subprocess.check_output(
                  ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              "source_hashes":{p.name:sha(p) for p in [Path(__file__),HERE/"modal_worker.py",
                              HERE/"protocol.py",HERE/"policies.py",ROOT/"scripts/common.py"]}}
    save(design_path,design)


def run(args):
    import modal
    design = load(args.freeze/"test-design.json")
    reg = load(args.freeze/"freeze.json")
    if sha(args.freeze/"freeze.json")!=design["freeze_sha256"] or sha(split_file("math","test"))!=design["source_sha256"]:
        raise ValueError("Frozen registry or test contents changed")
    for path in [Path(__file__),HERE/"modal_worker.py",HERE/"protocol.py",HERE/"policies.py",ROOT/"scripts/common.py"]:
        if design["source_hashes"][path.name] != sha(path):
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
    with reserve(args.minutes,True,name) as usage, modal.enable_output(), app.run(name=name):
        usage["app_id"]=app.app_id
        app.set_tags({"project":"gateway-final","split":"test","block":str(args.block)})
        workers={w:Worker.with_options(gpu=MODAL_GPUS[w],cpu=(2,4),memory=(8192,32768))(
            worker=w,revision=rev,block=name) for w,rev in REVISIONS.items()}

        def call(w,arm,rows,tag):
            path=base/f"{tag}-{idx:03d}.json.gz"
            request=digest([info,w,arm,rows])
            if path.is_file():
                result=load(path)
                if result["request_sha256"]!=request:
                    raise ValueError("Confirmation replay mismatch")
            else:
                result=workers[w].generate.remote(rows,arm) if rows else {"answers":[],"arm":arm,"elapsed_s":0}
                if [r["id"] for r in result["answers"]]!=[r["id"] for r in rows]:
                    raise ValueError("Worker returned different IDs")
                result.update(request_sha256=request,recorded_utc=now())
                save(path,result)
            return {r["id"]:r for r in result["answers"]}

        for idx,s in enumerate(range(0,len(ordered),args.shard)):
            rows=[by_id[i] for i in ordered[s:s+args.shard]]
            a_choice=decide(models["A"],rows,reg["family_finalists"]["A"]["rule"])
            # For A the action is committed before any worker output is generated.
            choices={r["id"]:{"A":bool(x)} for r,x in zip(rows,a_choice)}
            want_prefix=[r for r in rows if "B" in models and (primary["family"]=="B" or r["id"] in audit)]
            prefixes=call("medium","prefix",want_prefix,"prefix") if want_prefix else {}
            states=[]
            for row in want_prefix:
                p=prefixes[row["id"]]
                states.append({**row,"eligible":p["finish"]=="length" and len(p["token_ids"])==CHECKPOINT,
                               "prefix":p["text"],"prefix_lp":p["logprobs"],"prefix_ids":p["token_ids"],
                               "prefix_text":p["text"],"prefix_tokens":len(p["token_ids"])})
            if states:
                for f in ("B","masked"):
                    ch=decide(models[f],states,reg["family_finalists"][f]["rule"])
                    for r,x in zip(states,ch):
                        choices[r["id"]][f]=bool(x)
            save(base/f"decisions-{idx:03d}.json.gz",choices)
            # Direct references cover all IDs; standalone outputs also evaluate prompt policies.
            if primary["family"]=="A":
                for w,choose7 in (("medium",False),("large",True)):
                    call(w,"direct",[r for r in rows if choices[r["id"]]["A"]==choose7],f"primary-{w}")
            for w in ("medium","large"):
                call(w,"direct",rows,f"reference-{w}")
            for w,arm,choose7 in (("medium","stay",False),("large","switch",True)):
                selected=[{k:r[k] for k in ("id","question","prefix_ids","prefix_text","prefix_tokens")}
                          for r in states if r["eligible"] and (r["id"] in audit or choices[r["id"]]["B"]==choose7)]
                if states:
                    call(w,arm,selected,arm)
            print(f"{name} completed shard {idx}",flush=True)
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
