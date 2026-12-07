"""Summarize the prospectively registered worker-informed follow-up."""
from collections import Counter
import numpy as np

from analyze import holm, interval, summarize_traces
from archive import digest, pack
from data import HERE, WORK, load, save
from operating import at_budget, frontier, random_at

RESULT=HERE/"results"


def main():
    freeze=load(RESULT/"worker-freeze.json")
    original=load(RESULT/"freeze.json")
    with np.load(RESULT/"worker-predictions.npz",allow_pickle=False) as src:
        data=dict(src)
    values=data["outcomes"]
    ys,yb,ts,tb=values.T
    n=len(ys)
    blocks=[np.column_stack([ys,yb,ts,5*tb])]
    traces={}
    layout={}
    all_configs=dict(freeze["arms"])
    all_configs.update({"plain_"+k:original["arms"][k]["configs"] for k in ("gateway","handoff","combined")})
    for name,configs in all_configs.items():
        z=data["prior"][None] if name.startswith("prior_") else data[name]
        curves=[frontier(scores,values,np.asarray(cfg["thresholds"]),details=True) for scores,cfg in zip(z,configs,strict=True)]
        traces[name]=curves
        grid=len(configs[0]["thresholds"][0])
        arr=np.stack([np.stack([s["accuracy"],s["cost"]]) for s in curves])
        blocks.append(arr.transpose(2,0,1,3).reshape(n,-1))
        layout[name]=(len(configs),2,grid)
    target=5*np.mean(tb,dtype=float)*freeze["budget_fraction"]
    systems,_=summarize_traces(traces,{"arms":{k:{"configs":v} for k,v in all_configs.items()}},target,target)
    matrix=np.ascontiguousarray(np.concatenate(blocks,axis=1),dtype=np.float32)
    b_total=freeze["bootstrap_draws"]
    rng=np.random.default_rng(freeze["bootstrap_seed"])
    samples={}
    for start in range(0,b_total+1,64):
        b=min(64,b_total+1-start)
        counts=rng.multinomial(n,np.full(n,1/n),size=b).astype(np.float32)
        weights=rng.multinomial(5,np.full(5,0.2),size=b)/5
        if start==0:
            counts[0]=1
            weights[0]=0.2
        means=(counts@matrix).astype(float)/n
        s,big,cs,cb=means[:,:4].T
        budget=cb*freeze["budget_fraction"]
        results=dict(small=s,large=big,random=random_at(s,big,cs,cb,budget))
        pos=4
        for name,shape in layout.items():
            width=int(np.prod(shape))
            y,c=means[:,pos:pos+width].reshape(b,*shape).transpose(2,0,1,3)
            pos+=width
            a=at_budget(y,c,budget[:,None])
            results[name]=(a*weights).sum(1) if shape[0]==5 else a[:,0]
        for k,v in results.items():
            samples.setdefault(k,[]).append(v)
    samples={k:np.concatenate(v) for k,v in samples.items()}
    point={k:dict(accuracy=float(v[0]),ci95=interval(v[1:])) for k,v in samples.items()}
    for name,system in systems.items():
        m=system["matched"]
        if abs(m["cost"]-target)>1e-7 or abs(m["accuracy"]-point[name]["accuracy"])>1e-5:
            raise ValueError(f"Cost and accuracy replay disagree for {name}")
        if abs(np.mean(ys,dtype=float)+m["rescue"]-m["harm"]-m["accuracy"])>1e-8:
            raise ValueError(f"Rescues and harmful transfers do not recover accuracy for {name}")
    pairs=[("gateway","random"),("combined","gateway"),("combined","handoff"),
           ("gateway","prior_gateway"),("handoff","prior_handoff"),("combined","prior_combined"),
           ("prior_gateway","random"),("combined","random"),("handoff","random"),
           ("gateway","plain_gateway"),("handoff","plain_handoff"),("combined","plain_combined")]
    differences=[]
    for i,(a,b) in enumerate(pairs):
        diff=samples[a]-samples[b]
        v=diff[1:]
        p=min(1.,2*(1+min(np.count_nonzero(v<=0),np.count_nonzero(v>=0)))/(len(v)+1))
        differences.append(dict(first=a,second=b,difference=float(diff[0]),ci95=interval(v),bootstrap_p=p,primary=i<3))
    for row,p in zip(differences[:3],holm([x["bootstrap_p"] for x in differences[:3]]),strict=True):
        row["holm_p"]=p
    save(RESULT/"worker-estimates.json",dict(n=n,target=target,small_cost=float(np.mean(ts,dtype=float)),
         large_cost=float(5*np.mean(tb,dtype=float)),accuracies=point,systems=systems,comparisons=differences))
    raw=sorted((WORK/"raw").glob("*/math_fresh/*.json.gz"))
    if raw:
        if len(raw)!=2*int(np.ceil(n/128)):
            raise ValueError("Incomplete follow-up worker archive")
        pack(RESULT/"followup-outputs.tar.gz",[*raw,WORK/"banks/fresh.json.gz"])
        save(RESULT/"worker-provenance.json",dict(
            questions_sha256=digest(RESULT/"followup-questions.json.gz"),
            outputs_sha256=digest(RESULT/"followup-outputs.tar.gz"), predictions_sha256=digest(RESULT/"worker-predictions.npz"),
            fresh_bank_sha256=digest(WORK/"banks/fresh.json.gz"), dev_freeze_sha256=digest(RESULT/"worker-freeze.json"),
            level_counts=dict(Counter(r["level"] for r in load(RESULT/"followup-questions.json.gz")))))
        weights=list((WORK/"worker-aware").glob("*/*.pt"))
        warm=[WORK/"checkpoints"/str(seed)/"warm-0.pt" for seed in freeze["seeds"]]
        if not weights:
            return
        if len(weights)!=15:
            raise ValueError("Missing worker-informed adapters")
        pack(WORK/"worker-aware-adapters.tar.gz",[*weights,*warm])
        logs={str(p.relative_to(WORK/"worker-aware")):load(p) for p in (WORK/"worker-aware").glob("*/*.json")}
        save(RESULT/"worker-training.json.gz",logs)


if __name__=="__main__":
    main()
