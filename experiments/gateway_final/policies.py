"""Fit action-value regressions on paired train outcomes and freeze the dev decision."""
import argparse
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from protocol import ART, SEED, load, save, sha
from score_branches import arrays, bank_report, stratified_draws

FAMILIES = {"A": ("direct3","direct7"), "B": ("stay","switch"), "masked": ("stay","switch")}
LAMBDAS = sorted(set([0.,.3,*np.logspace(-2,0,21).tolist()]))
WORD = HashingVectorizer(n_features=2048,ngram_range=(1,2),alternate_sign=True)
CHAR = HashingVectorizer(n_features=2048,analyzer="char",ngram_range=(3,4),alternate_sign=True)


def features(rows, family, scaler, fit=False):
    question = [r["question"] for r in rows]
    components = [WORD.transform(question),CHAR.transform(question)]
    values = [[len(q),len(q.split()),sum(c.isdigit() for c in q)] for q in question]
    if family == "B":
        prefix = [r["prefix"] for r in rows]
        components.extend([WORD.transform(prefix),CHAR.transform(prefix)])
        for v,r in zip(values,rows):
            lp = r["prefix_lp"]
            v.extend([np.mean(lp),np.mean(lp[-32:]),np.mean(lp[-32:])-np.mean(lp[:32])])
    numeric = scaler.fit_transform(values) if fit else scaler.transform(values)
    return hstack([*components,csr_matrix(numeric)],format="csr")


def fit_policy(rows, family):
    train = rows if family == "A" else [r for r in rows if r["eligible"]]
    first,second = FAMILIES[family]
    gain = (arrays(train,second)-arrays(train,first)).T
    scaler = StandardScaler()
    x = features(train,family,scaler,fit=True)
    return {"model":Ridge(alpha=1.0,solver="lsqr",tol=1e-7).fit(x,gain),
            "scaler":scaler,"family":family,"mean7_train":float(arrays(rows,"direct7")[1].mean())}


def decide(model,rows,rule):
    family = model["family"]
    eligible = np.array([family=="A" or r["eligible"] for r in rows],bool)
    chosen = np.zeros(len(rows),bool)
    if rule == "first" or not eligible.any():
        return chosen
    if rule == "second":
        return eligible
    selected = [r for r,e in zip(rows,eligible) if e]
    x = features(selected,family,model["scaler"])
    gain,extra = model["model"].predict(x).T
    chosen[eligible] = gain > float(rule)*extra/model["mean7_train"]
    return chosen


def outcome(rows,family,chosen):
    first,second = FAMILIES[family]
    return np.where(chosen[None,:],arrays(rows,second),arrays(rows,first))


def read_scored(paths,split):
    rows=[]
    seen=set()
    for path in paths:
        manifest=load(path/"manifest.json")
        if manifest["settings"]["split"]!=split or manifest["status"]!="complete":
            raise ValueError("Unexpected split or incomplete collection")
        if load(path/"summary.json")["manifest_sha256"] != sha(path/"manifest.json"):
            raise ValueError("Score provenance differs from run")
        bank=load(path/"scored.json.gz")
        for row in bank:
            if row["id"] in seen:
                raise ValueError("Use each ID once in a fitting or selection bank")
            seen.add(row["id"])
        rows.extend(bank)
    return rows


def choose_point(rows, points):
    ref = arrays(rows,"direct7").mean(axis=1)
    within = [p for p in points if p["mean_cost"] <= .80*ref[1]]
    meets = [p for p in within if p["accuracy"] >= ref[0]-.02]
    if meets:
        return min(meets,key=lambda p:(p["mean_cost"],p["family"]!="A",-p["accuracy"])),True
    if not within:
        raise ValueError("No candidate is within the development cost budget")
    return min(within,key=lambda p:(-p["accuracy"],p["mean_cost"],p["family"]!="A")),False


def freeze(train,dev,output,include_b):
    if output.exists():
        raise FileExistsError(f"Freeze directory already exists: {output}")
    tr,va = read_scored(train,"train"),read_scored(dev,"dev")
    if {r["id"] for r in tr} & {r["id"] for r in va}:
        raise ValueError("Train and development overlap")
    output.mkdir(parents=True)
    points, finalists, model_hashes = [],{},{}
    for family in (("A","B","masked") if include_b else ("A",)):
        model=fit_policy(tr,family)
        model_path=output/f"{family}.joblib"
        joblib.dump(model,model_path,compress=3)
        model_hashes[family]=sha(model_path)
        family_points=[]
        for rule in ["first",*LAMBDAS,"second"]:
            chosen=decide(model,va,rule)
            y,c=outcome(va,family,chosen)
            family_points.append({"family":family,"rule":rule,"accuracy":float(y.mean()),
                                  "mean_cost":float(c.mean()),"fraction_selected":float(chosen.mean())})
        points.extend(family_points)
        finalists[family]=choose_point(va,family_points)[0]
    primary,qualified=choose_point(va,[p for p in points if p["family"]!="masked"])
    contrasts={}
    if include_b:
        target=finalists["B"]["mean_cost"]
        for f in ("A","masked"):
            # Freeze the dev brackets before observing any test outcomes.
            ordered=sorted((p for p in points if p["family"]==f),key=lambda p:(p["mean_cost"],-p["accuracy"]))
            frontier=[]
            for pt in ordered:
                if not frontier or pt["accuracy"]>frontier[-1]["accuracy"]:
                    frontier.append(pt)
            low=[p for p in frontier if p["mean_cost"]<=target]
            high=[p for p in frontier if p["mean_cost"]>=target]
            contrasts[f]=[low[-1],high[0]] if low and high else None
    model=joblib.load(output/f'{primary["family"]}.joblib')
    decision=decide(model,va,primary["rule"])
    y,c=outcome(va,primary["family"],decision)
    y7,c7=arrays(va,"direct7")
    difference=y-y7
    strata=stratified_draws(va,2000,SEED)
    interval=np.quantile(difference[strata].mean(axis=1),[.025,.975]).tolist()
    def hashes(paths):
        return {str(p.resolve().relative_to(ART)):sha(p/"scored.json.gz") for p in paths}
    registry={"primary":primary,"qualified_on_dev":qualified,"family_finalists":finalists,
              "paired_discordance":float(np.mean(y!=y7)),"paired_accuracy_gap":float(difference.mean()),
              "accuracy_gap_95pct_dev_descriptive":interval,"cost_ratio":float(c.mean()/c7.mean()),
              "n_train":len(tr),"n_dev":len(va),"train":hashes(train),"dev":hashes(dev),
              "dev_brackets":contrasts,"models_sha256":model_hashes,"code_sha256":sha(Path(__file__)),
              "diagnostic_if_unqualified":not qualified}
    save(output/"dev-grid.json",points)
    save(output/"freeze.json",registry)
    return registry


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train",type=Path,nargs="+",required=True)
    cli.add_argument("--dev",type=Path,nargs="+",required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--family",choices=["A","AB"],required=True)
    a=cli.parse_args()
    print(freeze(a.train,a.dev,a.output,a.family=="AB"))
