"""Report only a complete, frozen test design. Preserve pairing across questions and launches."""
import argparse
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from protocol import ROOT, SEED, load, save, sha
from common import read_jsonl,split_file
from policies import decide
from score import score_one
from score_branches import stratified_draws


def read_block(root, block, design, reg, data, models):
    full, audit = {}, {}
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
            if tag=="decisions":
                bank.setdefault(tag,{}).update(contents)
            else:
                bank.setdefault(tag,{}).update({r["id"]:r for r in contents["answers"]})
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
    return np.stack([full[i] for i in design["ids"]]),audit


def estimate(v):
    # Axis order: policy/reference, then correctness and weighted cost.
    pg,ref,_ = v
    return np.array([pg[0]-ref[0],pg[1]-.8*ref[1],pg[1]/ref[1],pg[0],pg[1],ref[0],ref[1]])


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


def report(root,repeats=2000):
    design=load(root/"test-design.json")
    reg=load(root/"freeze.json")
    if design["freeze_sha256"]!=sha(root/"freeze.json") or design["source_sha256"]!=sha(split_file("math","test")):
        raise ValueError("Registry or split changed")
    models={}
    for f,h in reg["models_sha256"].items():
        path=root/f"{f}.joblib"
        if sha(path)!=h:
            raise ValueError("Frozen model hash mismatch")
        models[f]=joblib.load(path)
    data={r["id"]:r for r in read_jsonl(split_file("math","test"))}
    ids=design["ids"]
    blocks,audits=zip(*(read_block(root,b,design,reg,data,models) for b in range(design["blocks"])))
    matrix=np.stack(blocks)
    summary=estimate(matrix.mean(axis=(0,1)))
    rng=np.random.default_rng(SEED)
    block_draws=rng.integers(len(blocks),size=(repeats,len(blocks)))
    id_draws=stratified_draws([data[i] for i in ids],repeats,SEED+1)
    def draws(arr,id_samples):
        for run,ix in zip(block_draws,id_samples):
            yield arr[run[:,None],ix[None,:]].mean(axis=(0,1))
    boot=np.stack([estimate(v) for v in draws(matrix,id_draws)])
    bounds=np.quantile(boot,[.025,.975],axis=0)
    names=["accuracy_gap","cost_minus_80pct_7b","cost_ratio","gateway_accuracy","gateway_cost","7b_accuracy","7b_cost"]
    result={"n":len(ids),"blocks":len(blocks),"registry_sha256":sha(root/"freeze.json"),
            "design_sha256":sha(root/"test-design.json"),"scorer_sha256":sha(ROOT/"scripts/score.py"),
            "bootstrap":{"seed":SEED,"repeats":repeats,"method":"crossed launch and stratified question"},
            "estimates":{k:{"mean":summary[j],"ci95":bounds[:,j].tolist()} for j,k in enumerate(names)},
            "per_block":[dict(zip(names,estimate(v.mean(axis=0)))) for v in blocks],
            "leave_one_block_out":[dict(zip(names,estimate(np.delete(matrix,j,axis=0).mean(axis=(0,1)))))
                                   for j in range(len(blocks))] if len(blocks)>1 else []}
    result["qualified"]=bool(reg["qualified_on_dev"] and len(blocks)>1 and bounds[0,0]>-.02 and bounds[1,1]<=0)
    result["limited_run_precision"]=len(blocks)<5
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
            valid=[x for x in reps if x is not None]
            # An equal-spend CI requires interval support in both tails.
            audit_res[name]={"paired_gap":point,"outside_bracket_replicates":len(reps)-len(valid),
                             "ci95":np.quantile(valid,[.025,.975]).tolist() if point is not None and len(valid)==len(reps) else None}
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
