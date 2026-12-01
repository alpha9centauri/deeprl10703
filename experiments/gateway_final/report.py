"""Report only a complete, frozen test design. Preserve pairing across questions and launches."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from protocol import HERE, ROOT, SEED, load, save, sha
from common import read_jsonl,split_file
from policies import decide
from score import score_one
from score_branches import stratified_draws


def routed_answer(bank, i, family, chosen, timed=False):
    if family == "A":
        worker = "large" if chosen else "medium"
        tag = "timed-" if timed else "reference-"
        answer = bank[tag + worker][i]
        return answer["text"], (5 if chosen else 2) * len(answer["token_ids"])
    tag = "timed-" if timed else ""
    prefix = bank[tag + "prefix"][i]
    n = len(prefix["token_ids"])
    if n != 256 or prefix["finish"] != "length":
        return prefix["text"], 2 * n
    answer = bank[tag + ("switch" if chosen else "stay")][i]
    return prefix["text"] + answer["text"], 2 * n + (5 if chosen else 2) * len(answer["token_ids"])


def read_block(root, block, design, reg, data, models):
    full, audit = {}, {}
    replay_ids = set(design.get("replay_ids", []))
    replay_counts = Counter()
    timings = defaultdict(Counter)
    containers = {}
    fp=sha(root/"test-design.json")
    for path in sorted((root/"test-runs"/f"b{block:02d}").glob("*/manifest.json")):
        m=load(path)
        if m["status"]!="complete" or m["settings"]["design_sha256"]!=fp:
            raise ValueError(f"Incomplete or incompatible block {path}")
        bank={}
        for name,h in m["outputs_sha256"].items():
            if sha(path.parent/name)!=h:
                raise ValueError(f"Invalid provenance on {name}")
            tag=name.rsplit("-",1)[0]
            contents=load(path.parent/name)
            if tag in ("decisions", "timed-decisions"):
                bank.setdefault(tag,{}).update(contents)
            else:
                bank.setdefault(tag,{}).update({r["id"]:r for r in contents["answers"]})
                if contents["answers"]:
                    timings[tag]["calls"] += 1
                    timings[tag]["questions"] += len(contents["answers"])
                    timings[tag]["generation_seconds"] += contents["elapsed_s"]
                    timings[tag]["input_tokens"] += sum(r["input_tokens"] for r in contents["answers"])
                    info = contents["provenance"]
                    containers[info["container"]] = {"worker": info["worker"], "gpu": info["gpu"],
                                                     "load_seconds": info["load_seconds"]}
        for i in m["settings"]["ids"]:
            if i in full:
                raise ValueError("Repeated ID within launch")
            gold=data[i]["gold"]
            def measured(record, weight, before="", prefix_tokens=0):
                y,_=score_one(gold,before+record["text"])
                return np.array([float(y),2*prefix_tokens+weight*len(record["token_ids"])])
            direct3=measured(bank["reference-medium"][i],2)
            direct7=measured(bank["reference-large"][i],5)
            choices=bank["decisions"][i]
            if i in replay_ids:
                family = reg["primary"]["family"]
                original = choices[family]
                live = bank["timed-decisions"][i]
                baseline_text, baseline_cost = routed_answer(bank, i, family, original)
                live_text, live_cost = routed_answer(bank, i, family, live, timed=True)
                replay_counts["questions"] += 1
                replay_counts["decision_matches"] += int(original == live)
                replay_counts["exact_text_matches"] += int(baseline_text == live_text)
                replay_counts["correctness_disagreements"] += int(score_one(gold, baseline_text)[0] != score_one(gold, live_text)[0])
                replay_counts["total_live_minus_replay_cost"] += live_cost - baseline_cost
            pred=None
            if reg["primary"]["family"]=="A":
                key="large" if choices["A"] else "medium"
                pred=measured(bank[f"primary-{key}"][i],5 if choices["A"] else 2)
            all_audit=i in design["audit_ids"]
            p=bank.get("prefix",{}).get(i)
            if p is not None:
                eligible=len(p["token_ids"])==256 and p["finish"]=="length"
                branches={}
                if not eligible:
                    branches=dict.fromkeys(["stay","switch"],measured(p,2))
                else:
                    for arm,weight in [("stay",2),("switch",5)]:
                        if i in bank.get(arm,{}):
                            branches[arm]=measured(bank[arm][i],weight,p["text"],256)
                selected=branches["switch" if choices["B"] else "stay"]
                if pred is None:
                    pred=selected
                if all_audit:
                    row={**data[i],"eligible":eligible,"prefix":p["text"],"prefix_lp":p["logprobs"]}
                    item={"B":selected,"blind0":direct3,"blind1":direct7,
                          "random0":branches["stay"],"random1":branches["switch"],
                          "eligible":eligible,"switched":choices["B"]}
                    for f in ("A","masked"):
                        brackets=reg["dev_brackets"].get(f)
                        if brackets:
                            options=[direct3,direct7] if f=="A" else [branches["stay"],branches["switch"]]
                            for j,point in enumerate(brackets):
                                item[f+str(j)]=options[int(decide(models[f],[row],point["rule"])[0])]
                    audit[i]=item
            if pred is None:
                raise ValueError("Missing live policy outcome")
            full[i]=np.stack([pred,direct7,direct3])
    if set(full)!=set(design["ids"]):
        raise ValueError("Missing prespecified questions")
    if replay_counts["questions"] != len(replay_ids) or timings.get("timed-direct7", {}).get("questions", 0) != len(replay_ids):
        raise ValueError("Incomplete matched timing or replay audit")
    serving = {"replay": dict(replay_counts), "batches_by_arm": dict(timings), "containers": containers,
               "matched_gateway_generation_s": sum(v["generation_seconds"] for k, v in timings.items()
                                                    if k.startswith("timed-") and k != "timed-direct7"),
               "matched_7b_generation_s": timings.get("timed-direct7", {}).get("generation_seconds", 0)}
    return np.stack([full[i] for i in design["ids"]]),audit,serving


def estimate(v):
    # Axis order: policy/reference, then correctness and weighted cost.
    pg,ref,direct3 = v
    return np.array([pg[0]-ref[0],pg[1]-.8*ref[1],pg[1]/ref[1],*pg,*ref,*direct3])


def matched_difference(values):
    b,lo,hi=values
    if lo[1]>hi[1]:
        lo,hi=hi,lo
    if not lo[1]-1e-8 <= b[1] <= hi[1]+1e-8:
        return None
    if hi[1]-lo[1]<1e-8:
        return float(b[0]-max(lo[0],hi[0]))
    mix=(b[1]-lo[1])/(hi[1]-lo[1])
    return float(b[0]-((1-mix)*lo[0]+mix*hi[0]))


def matched_interval(point, resamples):
    valid = [value for value in resamples if value is not None]
    outside = len(resamples) - len(valid)
    return {"paired_gap": point, "outside_bracket_replicates": outside,
            "ci95": np.quantile(valid, [.025, .975]).tolist() if point is not None and outside == 0 else None}


def report(root,repeats=2000):
    design=load(root/"test-design.json")
    reg=load(root/"freeze.json")
    if design["freeze_sha256"]!=sha(root/"freeze.json") or design["source_sha256"]!=sha(split_file("math","test")):
        raise ValueError("Registry or split changed")
    for name, expected in design["source_hashes"].items():
        path = (ROOT / "scripts" if name in ("common.py", "score.py") else HERE) / name
        if sha(path) != expected:
            raise ValueError(f"Source changed after the design was locked: {name}")
    models={}
    for f,h in reg["models_sha256"].items():
        path=root/f"{f}.joblib"
        if sha(path)!=h:
            raise ValueError("Frozen model hash mismatch")
        models[f]=joblib.load(path)
    data={r["id"]:r for r in read_jsonl(split_file("math","test"))}
    ids=design["ids"]
    blocks,audits,serving=zip(*(read_block(root,b,design,reg,data,models) for b in range(design["blocks"])))
    matrix=np.stack(blocks)
    summary=estimate(matrix.mean(axis=(0,1)))
    rng=np.random.default_rng(SEED)
    block_draws=rng.integers(len(blocks),size=(repeats,len(blocks)))
    id_draws=stratified_draws([data[i] for i in ids],repeats,SEED+1)
    def draws(arr,id_samples):
        for run,ix in zip(block_draws,id_samples):
            yield arr[run[:,None],ix[None,:]].mean(axis=(0,1))
    means = list(draws(matrix, id_draws))
    boot=np.stack([estimate(v) for v in means])
    bounds=np.quantile(boot,[.025,.975],axis=0)
    names=["accuracy_gap","cost_minus_80pct_7b","cost_ratio","gateway_accuracy","gateway_cost","7b_accuracy","7b_cost",
           "3b_accuracy","3b_cost"]
    result={"n":len(ids),"blocks":len(blocks),"registry_sha256":sha(root/"freeze.json"),
            "design_sha256":sha(root/"test-design.json"),"scorer_sha256":sha(ROOT/"scripts/score.py"),
            "bootstrap":{"seed":SEED,"repeats":repeats,"method":"crossed launch and stratified question"},
            "estimates":{k:{"mean":summary[j],"ci95":bounds[:,j].tolist()} for j,k in enumerate(names)},
            "per_block":[dict(zip(names,estimate(v.mean(axis=0)))) for v in blocks],
            "leave_one_block_out":[dict(zip(names,estimate(np.delete(matrix,j,axis=0).mean(axis=(0,1)))))
                                   for j in range(len(blocks))] if len(blocks)>1 else []}
    result["qualified"]=bool(reg["qualified_on_dev"] and len(blocks)>1 and bounds[0,0]>-.02 and bounds[1,1]<=0)
    result["limited_run_precision"]=len(blocks)<5
    result["serving_by_block"] = list(serving)
    result["primary_minus_matched_blind"] = matched_interval(
        matched_difference(matrix.mean(axis=(0, 1))), [matched_difference(mean) for mean in means])
    audit_ids=design["audit_ids"]
    if audit_ids and "B" in models:
        if any(set(a)!=set(audit_ids) for a in audits):
            raise ValueError("Incomplete paired audit")
        audit_res={}
        ix=stratified_draws([data[i] for i in audit_ids],repeats,SEED+2)
        for name in ("A","masked","blind","random"):
            if not all(name+"0" in a[i] for a in audits for i in audit_ids):
                audit_res[name]={"status":"no dev bracket"}
                continue
            v=np.array([[np.stack([a[i][k] for k in ["B",name+"0",name+"1"]]) for i in audit_ids] for a in audits])
            point=matched_difference(v.mean(axis=(0,1)))
            reps=[matched_difference(m) for m in draws(v,ix)]
            audit_res[name]=matched_interval(point, reps)
        cells=Counter()
        for a in audits:
            for i in audit_ids:
                v=a[i]
                if v["eligible"]:
                    cells[f'{"switched" if v["switched"] else "stayed"}_{int(v["random0"][0])}{int(v["random1"][0])}']+=1
        result.update(audit_n=len(audit_ids),audit_contrasts=audit_res,eligible_counts_across_launches=dict(cells))
    save(root/"final-results.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("freeze",type=Path)
    a=p.parse_args()
    print(report(a.freeze)["estimates"])
