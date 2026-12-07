"""Make one decision with the prospectively evaluated worker-informed router."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer

from data import HERE, PREFIX, WORK, load
from freeze import file_hash
from laya_policy import Policy,state_text
from prompt_baseline import INSTRUCTION,MODEL,REVISION
from train import checkpoint,restore
from worker_probe import predict


def decide(arm,seed,question,ids=None,hidden=None):
    if not question.strip():
        raise ValueError("Supply a nonempty question")
    stage="entry" if ids is None else "late"
    if stage=="entry" and arm=="handoff":
        return dict(stage=stage,action="start_small")
    if stage=="late" and arm=="gateway":
        return dict(stage=stage,action="finish_small")
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    row={"question":question}
    if stage=="late":
        if len(ids)!=PREFIX or not all(type(i) is int for i in ids):
            raise ValueError("Supply the first 256 emitted Qwen token IDs")
        row["prefix"]=tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).rstrip("\ufffd")
    if hidden is None:
        worker=AutoModel.from_pretrained(MODEL,revision=REVISION,dtype=torch.bfloat16,local_files_only=True).cuda().eval()
        text=tokenizer.apply_chat_template([dict(role="user",content=question+"\n"+INSTRUCTION)],
                                           tokenize=False,add_generation_prompt=True)
        batch=tokenizer(text,add_special_tokens=False,return_tensors="pt").to("cuda")
        with torch.inference_mode():
            hidden=worker(**batch,use_cache=False).last_hidden_state[0,-1].float().cpu().numpy().astype(np.float16)
        del worker
    with np.load(HERE/"results/worker-probe.npz") as probe:
        prior=float(predict(probe,hidden)[0])
    spec=load(HERE/"results/worker-freeze.json")
    config=next(c for c in spec["arms"][arm] if c["seed"]==seed)
    path=WORK/"worker-aware"/str(seed)/(arm+".pt")
    if file_hash(path)!=config["checkpoint_sha256"]:
        raise ValueError("The RL checkpoint differs from the follow-up freeze")
    policy=Policy()
    policy.adapt(seed)
    state=state_text(row,stage)
    restore(policy,checkpoint(seed,"warm",0))
    initial,_=policy.live(state,stage)
    restore(policy,path)
    tuned,_=policy.live(state,stage)
    logit=prior+spec["scale"]*(tuned-initial)
    cut=config["thresholds"][int(stage=="late")][config["deployment_index"]]
    actions=("start_small","run_large") if stage=="entry" else ("finish_small","restart_large")
    return dict(stage=stage,action=actions[int(logit>cut)],logit_difference=logit,threshold=cut,worker_prior=prior)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=["gateway","handoff","combined"],required=True)
    parser.add_argument("--seed",type=int,choices=range(6101,6106),default=6101)
    parser.add_argument("--question",required=True)
    parser.add_argument("--prefix-ids",type=Path)
    parser.add_argument("--prompt-state",type=Path,help="Optional .npy final 1.5B hidden state at the last prompt token")
    a=parser.parse_args()
    print(json.dumps(decide(a.arm,a.seed,a.question,load(a.prefix_ids) if a.prefix_ids else None,
                            np.load(a.prompt_state,allow_pickle=False) if a.prompt_state else None)))
