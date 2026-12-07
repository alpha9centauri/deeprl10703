"""Train and freeze Laya residual policies initialized at a frozen worker-specific prior."""
import argparse
import subprocess

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from data import HERE, ROOT, WORK, load, save
from freeze import file_hash
from operating import FRACTION, frontier, thresholds
from prompt_baseline import embedding
from train import Bank, Policy, SEEDS, checkpoint, draws, episode_loss, optimizer, restore, save_weights, update

ARMS = ("gateway","handoff","combined")
RESULT = HERE / "results"
OUT = WORK / "worker-aware"
SCALE = 0.25


def prior(train, bank, split):
    mask = np.array([r["role"]=="warm" and r["dataset"]=="math" for r in train.rows])
    raw = embedding("train",train)[mask]
    pca, scaler = PCA(32, random_state=0), StandardScaler()
    x = scaler.fit_transform(pca.fit_transform(raw))
    xx = scaler.transform(pca.transform(embedding(split,bank)))
    fits = [LogisticRegression(C=1.,max_iter=5000).fit(x,y[mask]) for y in train.values[:,:2].T]
    def gap(data):
        return fits[1].predict_proba(data)[:,1]-fits[0].predict_proba(data)[:,1]
    warm = gap(x)
    z = np.clip((gap(xx)-warm.mean())/warm.std(),-4,4)-0.3
    return np.stack([z,z],axis=1).astype(np.float32)


def model_for(seed):
    p = Policy()
    p.adapt(seed)
    restore(p,checkpoint(seed,"warm",0))
    return p


def fit():
    if (RESULT/"worker-freeze.json").exists():
        raise FileExistsError("The worker-aware policies have already been frozen")
    train, dev = Bank("train"), Bank("dev")
    t_prior, d_prior = prior(train,train,"train"),prior(train,dev,"dev")
    target = FRACTION*5*dev.values[:,3].mean(dtype=float)
    configs = {k:[] for k in (*ARMS,*["prior_"+a for a in ARMS])}
    dev_archive = {}
    for seed in SEEDS:
        model = model_for(seed)
        steps = draws(train,seed)
        t_base = train.score(model,"combined",np.unique(steps))
        d_base = dev.score(model,"combined")
        for arm in ARMS:
            restore(model,checkpoint(seed,"warm",0))
            torch.manual_seed(seed)
            path = OUT/str(seed)/(arm+".pt")
            if not path.exists():
                opt = optimizer(model)
                stats = []
                for idx in steps:
                    raw = train.logits(model,idx,arm)
                    initial = torch.as_tensor(t_base[idx],device=model.device)
                    fixed = torch.as_tensor(t_prior[idx],device=model.device)
                    logits = fixed+SCALE*(raw-initial)
                    loss = episode_loss(logits,fixed,torch.as_tensor(train.values[idx],device=model.device),arm)
                    norm = update(model,opt,loss) if loss.requires_grad else 0.
                    stats.append([loss.item(),norm])
                save_weights(model,path)
                save(path.with_suffix(".json"),stats)
            else:
                restore(model,path)
            trained = d_prior+SCALE*(dev.score(model,arm)-d_base)
            for name, values in ((arm,trained),("prior_"+arm,d_prior)):
                if name.startswith("prior_") and seed!=SEEDS[0]:
                    continue
                cut = thresholds(values,dev.values,arm,0.5)
                acc,cost = frontier(values,dev.values,cut)
                costs=cost.mean(0,dtype=float)
                configs[name].append(dict(seed=seed,thresholds=cut.tolist(),deployment_index=int(np.argmin(abs(costs-target))),
                                          checkpoint_sha256=None if name.startswith("prior_") else file_hash(path)))
                dev_archive[f"{name}_{seed}"] = values
            print(f"Worker-informed development {arm} seed {seed}",flush=True)
        del model
        torch.cuda.empty_cache()
    np.savez_compressed(RESULT/"worker-development.npz",ids=dev.ids,**dev_archive)
    save(RESULT/"worker-freeze.json",dict(seeds=SEEDS,arms=configs,scale=SCALE,updates=100,bootstrap_seed=70107,
         bootstrap_draws=5000,budget_fraction=FRACTION,fresh_questions=file_hash(RESULT/"followup-questions.json.gz")))


def score():
    lock = RESULT/"worker-freeze.json"
    if lock.read_bytes()!=subprocess.check_output(["git","show",f"HEAD:{lock.relative_to(ROOT)}"],cwd=ROOT):
        raise ValueError("Commit the follow-up freeze before evaluating")
    spec=load(lock)
    original=load(RESULT/"freeze.json")
    bank,train=Bank("fresh"),Bank("train")
    fixed=prior(train,bank,"fresh")
    if set(bank.ids) & (set(train.ids)|set(Bank("test").ids)|set(Bank("dev").ids)):
        raise ValueError("Overlapping questions in the follow-up")
    data=dict(ids=bank.ids,outcomes=bank.values,prior=fixed)
    all_scores={k:[] for a in ARMS for k in (a,"plain_"+a)}
    for i,seed in enumerate(SEEDS):
        model=model_for(seed)
        initial=bank.score(model,"combined")
        for arm in ARMS:
            path=OUT/str(seed)/(arm+".pt")
            if file_hash(path)!=spec["arms"][arm][i]["checkpoint_sha256"]:
                raise ValueError("Follow-up checkpoint checksum differs")
            restore(model,path)
            all_scores[arm].append(fixed+SCALE*(bank.score(model,arm)-initial))
            earlier=original["arms"][arm]
            plain=checkpoint(seed,arm,earlier["step"])
            if file_hash(plain)!=earlier["configs"][i]["checkpoint_sha256"]:
                raise ValueError("Original policy differs from the primary freeze")
            restore(model,plain)
            all_scores["plain_"+arm].append(bank.score(model,arm))
            print(f"Worker-informed fresh MATH {arm} seed {seed}",flush=True)
        del model
        torch.cuda.empty_cache()
    data.update({k:np.stack(v) for k,v in all_scores.items()})
    np.savez_compressed(RESULT/"worker-predictions.npz",**data)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["fit","score"])
    (fit if parser.parse_args().phase=="fit" else score)()
