"""Score paired rollout banks and bound the accuracy of a single checkpoint at the target spend."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from protocol import ART, CHECKPOINT, HERE, ROOT, SEED, load, save, sha
from common import read_jsonl, split_file
from score import score_one


def score_bank(directory):
    manifest = load(directory / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError(f"Incomplete generation bank: {directory}")
    cfg = manifest["settings"]
    source = split_file("math",cfg["split"])
    if sha(source) != cfg["input_sha256"]:
        raise ValueError("Scoring source differs from collection")
    dataset = {r["id"]:r for r in read_jsonl(source)}
    arms = defaultdict(dict)
    for name,expected in manifest["outputs_sha256"].items():
        path = directory / name
        if sha(path) != expected:
            raise ValueError(f"Corrupt shard: {path}")
        worker,arm,_ = name.split("-",2)
        rows = load(path)["answers"]
        dest = arms[worker,arm]
        if len({r["id"] for r in rows}) != len(rows) or any(r["id"] in dest for r in rows):
            raise ValueError("Duplicate response")
        dest.update({r["id"]:r for r in rows})
    out = []
    for i in cfg["ids"]:
        r = dataset[i]
        prefix = arms["medium","prefix"][i]
        pt = len(prefix["token_ids"])
        eligible = pt == CHECKPOINT and prefix["finish"] == "length"
        if len(prefix["logprobs"]) != pt or not np.isfinite(prefix["logprobs"]).all():
            raise ValueError(f"Incomplete prefix features on {i}")
        scored = {}
        for worker,arm,label in [("medium","direct","direct3"),("large","direct","direct7"),
                                 ("medium","stay","stay"),("large","switch","switch"),
                                 ("large","restart","restart")]:
            if arm == "restart" and not cfg["restart"]:
                continue
            prior = arm != "direct"
            if prior and not eligible:
                text,small,large,stop = prefix["text"],pt,0,prefix["finish"]
            else:
                rec = arms[worker,arm][i]
                text = (prefix["text"] if arm in ("stay","switch") else "")+rec["text"]
                nt = len(rec["token_ids"])
                small = (pt if prior else 0) + (nt if worker=="medium" else 0)
                large = nt if worker=="large" else 0
                stop = rec["finish"]
            if small+large > cfg["output_limit"]:
                raise ValueError(f"Exceeded output allowance on {i}/{arm}")
            ok,note = score_one(r["gold"],text)
            scored[label] = {"y":int(ok),"cost":2*small+5*large,"medium_tokens":small,"large_tokens":large,
                             "finish":stop,"score_note":note}
        full = arms["medium","direct"][i]["token_ids"]
        segmented = prefix["token_ids"] + (arms["medium","stay"][i]["token_ids"] if eligible else [])
        out.append({"id":i,"subject":r["subject"],"level":r["level"],"question":r["question"],
                    "prefix":prefix["text"],"prefix_lp":prefix["logprobs"],"eligible":eligible,
                    "stay_exact_match":full==segmented, "arms":scored})
    return out


def stratified_draws(rows, count, seed):
    groups = defaultdict(list)
    for j,r in enumerate(rows):
        groups[(r["subject"],r["level"])].append(j)
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(group,size=(count,len(group))) for _,group in sorted(groups.items())],axis=1)


def arrays(rows, arm):
    return np.array([[r["arms"][arm]["y"],r["arms"][arm]["cost"]] for r in rows],float).T


def oracle(stay,switch,budget):
    """Fractional optimum. Every purchased repair is worth exactly one extra correct answer."""
    y0,c0 = stay
    y1,c1 = switch
    first = (c1<c0) | ((c1==c0) & (y1>y0))
    y,c = np.where(first,y1,y0), np.minimum(c1,c0)
    extra = float(budget*len(c)-c.sum())
    if extra < -1e-7:
        return None
    prices = np.sort(np.abs(c1-c0)[np.maximum(y0,y1)>y])
    spent = np.cumsum(prices)
    k = int(np.searchsorted(spent,extra,side="right"))
    additional = k
    if k < len(prices):
        additional += max(0.0,extra-(spent[k-1] if k else 0.0))/prices[k]
    return float((y.sum()+additional)/len(c))


def bank_report(rows, resamples=2000):
    a = {key:arrays(rows,key) for key in rows[0]["arms"]}
    stay,switch,big = a["stay"],a["switch"],a["direct7"]
    def gap(idx):
        cap = .8*big[1,idx].mean()
        value = oracle(stay[:,idx],switch[:,idx],cap)
        return None if value is None else value-big[0,idx].mean()
    point = gap(np.arange(len(rows)))
    draws = [gap(idx) for idx in stratified_draws(rows,resamples,SEED)]
    valid = [g for g in draws if g is not None]
    return {"n":len(rows),"eligible":sum(r["eligible"] for r in rows),
            "stay_exact_matches":sum(r["stay_exact_match"] for r in rows),
            "stay_direct_discordance":float(np.mean(a["direct3"][0]!=stay[0])),
            "arms":{key:{"accuracy":float(v[0].mean()),"mean_weighted_cost":float(v[1].mean())} for key,v in a.items()},
            "paired_stay_switch_eligible":dict(Counter(f"{int(stay[0,i])}{int(switch[0,i])}" for i,r in enumerate(rows) if r["eligible"])),
            "hindsight_gap_at_80pct":point,
            "hindsight_gap_95pct_question_interval":np.quantile(valid,[.025,.975]).tolist() if valid else None,
            "infeasible_bootstrap_draws":len(draws)-len(valid),"resamples":resamples,"seed":SEED}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path,nargs="+")
    args=p.parse_args()
    for path in args.directory:
        rows=score_bank(path)
        save(path/"scored.json.gz",rows)
        report=bank_report(rows)
        report.update({"manifest_sha256":sha(path/"manifest.json"),"score_sha256":sha(ROOT/"scripts/score.py"),
                       "analysis_sha256":sha(Path(__file__)), "local_lock_sha256":sha(HERE/"local-requirements.lock")})
        save(path/"summary.json",report)
        print(path,report["n"],report["arms"],flush=True)


if __name__ == "__main__":
    main()
