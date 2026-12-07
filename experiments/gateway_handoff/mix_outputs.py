"""Publish worker outcomes, sampling diagnostics, research tables and figures."""
import argparse
import csv
import sys

import numpy as np

from archive import digest, pack
from data import DIVERSE_SPLITS, ROOT, WORK, load, questions, save
from mix_native import RESULT, store_npz

COHORTS = {"mixtest": "Numina", "reserve": "MATH reserve", "test": "Historical MATH", "transfer": "Historical GSM8K"}
CELLS = ("both_wrong", "large_only", "small_only", "both_correct")


def write_csv(filename, rows):
    with (RESULT / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def training_profile():
    training = load(RESULT / "training.json.gz")
    path = RESULT / "training-pool.npz"
    if not path.exists():
        pool = [r for s in ("train", "mixtrain") for r in load(WORK / "banks" / f"{s}.json.gz") if r["role"] != "warm"]
        manifest = {r["id"]: r["source"] for r in questions("mixtrain")}
        store_npz(path, ids=np.array([r["id"] for r in pool]), source=np.array([manifest.get(r["id"], r["dataset"]) for r in pool]),
                  outcomes=np.array([[r[k] for k in ("ys","yb","ts","tb")] for r in pool], dtype=np.int32))
    with np.load(path) as data:
        source, values = data["source"], data["outcomes"]
        cell = 2 * values[:, 0] + values[:, 1]
        labels = dict(zip(data["ids"], cell, strict=True))
    profile = []
    for group in sorted(set(source)):
        mask = source == group
        cells = np.bincount(cell[mask], minlength=4)
        profile.append(dict(source=group, n=int(mask.sum()), **dict(zip(CELLS, cells.tolist())),
                            small_accuracy=(cells[2]+cells[3])/cells.sum(), large_accuracy=(cells[1]+cells[3])/cells.sum()))
    write_csv("training-sources.csv", profile)
    sampled = []
    for recipe in ("historical", "historical_enriched", "expanded", "enriched", "corrected"):
        for stage in ("entry", "trajectory"):
            records = list(training[f"{recipe}_{stage}"].values())
            cells = np.mean([r["cells"] for r in records], axis=0) / records[0]["draws"]
            unique = np.mean([np.bincount([labels[q] for q in set(r["ids"])], minlength=4) for r in records], axis=0)
            sampled.append(dict(recipe=recipe, stage=stage, draws=records[0]["draws"],
                distinct=np.mean([r["distinct"] for r in records]), **dict(zip(CELLS, cells)),
                **{"unique_"+key: n for key, n in zip(CELLS, unique)}, disagreement=cells[1]+cells[2],
                small_accuracy=cells[2]+cells[3], large_accuracy=cells[1]+cells[3],
                weight_ess=np.mean([r["weight_ess"] for r in records])))
    write_csv("sampling.csv", sampled)
    return sampled


def strict_answers(split, chosen):
    sys.path.insert(0, str(ROOT / "scripts"))
    from score import score_one
    from trunc_agreement import boxed
    gold = {r["id"]: r["gold"] for r in questions(split)}
    strict, missing = {}, {}
    for worker in ("small", "large"):
        strict[worker], missing[worker] = {}, {}
        for path in sorted((WORK / "raw" / worker / f"numina_{split}").glob("*.json.gz")):
            for row in load(path)["rows"]:
                qid = row["id"]
                if qid in chosen:
                    box = boxed(row["text"])
                    strict[worker][qid] = int(bool(box) and score_one(gold[qid], "\\boxed{" + box + "}")[0])
                    missing[worker][qid] = not bool(box)
        if set(strict[worker]) != chosen:
            raise ValueError("Missing sensitivity-audit outputs")
    return strict, missing


def strict_box_audit():
    bank = load(WORK / "banks/mixtrain.json.gz")
    rng = np.random.default_rng(75118)
    cells = np.array([2*r["ys"] + r["yb"] for r in bank])
    ix = np.concatenate([rng.choice(np.flatnonzero(cells == k), min(100, np.sum(cells == k)), replace=False) for k in range(4)])
    strict, missing = strict_answers("mixtrain", {bank[i]["id"] for i in ix})
    report = {}
    for k, name in enumerate(CELLS):
        ids = [bank[i]["id"] for i in ix if cells[i] == k]
        alt = np.bincount([2*strict["small"][q]+strict["large"][q] for q in ids], minlength=4)
        report[name] = dict(n=len(ids), strict_cells=alt.tolist(),
            missing_final_box={w:sum(missing[w][q] for q in ids) for w in missing})
    save(RESULT / "box-audit.json", report)


def heldout_box_sensitivity():
    from mix_analysis import PRIMARY, SYSTEMS, scores
    from operating import at_budget, frontier, random_at
    split = "mixtest"
    with np.load(RESULT / f"scores-{split}.npz") as src:
        data = dict(src)
    ids, values = data["ids"], data["outcomes"].astype(float)
    archive = RESULT / "strict-box-answers.npz"
    if not archive.exists():
        strict, missing = strict_answers(split, set(ids))
        store_npz(archive, ids=ids, **{w: np.array([strict[w][i] for i in ids], dtype=np.int8) for w in strict},
                  **{"missing_" + w: np.array([missing[w][i] for i in ids]) for w in missing})
    with np.load(archive) as alt:
        np.testing.assert_array_equal(alt["ids"], ids)
        labels = np.column_stack([alt["small"], alt["large"]])
    evaluated = load(RESULT / f"results-{split}.json")
    calibration = load(RESULT / "freeze.json")["calibration"]["mixdev"]
    target = evaluated["budget"]
    v = np.column_stack([labels, values[:, 2:]])
    acc = {}
    for name in SYSTEMS:
        points = []
        for i, cfg in enumerate(calibration[name]):
            z = scores(data, name, i)
            curve = frontier(z, values, np.array(cfg["cut"]), details=True)
            delegated = curve["early"] + curve["late"]
            cost = curve["cost"].mean(0)
            a = at_budget(curve["accuracy"].mean(0), cost, target)
            np.testing.assert_allclose(a, evaluated["systems"][name]["seed_accuracy"][i], atol=1e-8)
            accuracy = v[:, :1] + delegated * (v[:, 1:2] - v[:, :1])
            points.append(at_budget(accuracy.mean(0), cost, target))
        acc[name] = float(np.mean(points))
    small, large, small_cost, large_tokens = v.mean(0)
    acc["random"] = float(random_at(small, large, small_cost, 5*large_tokens, target))
    contrasts = [*PRIMARY, ("enriched_combined", "prior_combined"), ("enriched_combined", "enriched_handoff"),
                 ("enriched_gateway", "random")]
    original_cells = (2*values[:,0] + values[:,1]).astype(int)
    alt_cells = 2*labels[:,0] + labels[:,1]
    counts = np.bincount(4*original_cells + alt_cells, minlength=16).reshape(4,4)
    save(RESULT / "scoring-sensitivity.json", dict(n=len(v), budget=target, small=small, large=large,
         original_to_strict_cells=counts.tolist(), accuracies=acc, contrasts=[
             dict(first=a, second=b, original=evaluated["systems"][a]["accuracy"] - evaluated["systems"][b]["accuracy"],
                  strict=acc[a]-acc[b]) for a,b in contrasts], labels_sha256=digest(archive)))


def collect_artifacts():
    raw = sorted(p for s in DIVERSE_SPLITS for p in (WORK / "raw").glob(f"*/*_{s}/*.json.gz"))
    banks = [WORK / "banks" / f"{s}.json.gz" for s in DIVERSE_SPLITS]
    for s, path in zip(DIVERSE_SPLITS, banks):
        np.testing.assert_array_equal([r["id"] for r in load(path)], [r["id"] for r in questions(s)])
    freeze = load(RESULT / "freeze.json")
    enriched, controls = [], []
    for name, hashes in freeze["actors"].items():
        recipe, kind = name.rsplit("_", 1)
        model = WORK / "diversity/actors/6101" / f"{recipe}-{kind}.pt"
        if digest(model) != hashes["6101"]:
            raise ValueError(f"Released weights differ from the freeze for {name}")
        (enriched if recipe == "enriched" else controls).append(model)
    archives = {
        "worker-outputs.tar.gz": raw + banks,
        "worker-states.tar.gz": [WORK / "diversity" / f"design-{s}.npz" for s in ("train", "dev", "test", "transfer", *DIVERSE_SPLITS)],
        "warm-adapters.tar.gz": [WORK / "checkpoints" / str(seed) / "warm-0.pt" for seed in freeze["seeds"]],
        "enriched-actors-6101.tar.gz": enriched,
        "comparison-actors-6101.tar.gz": controls,
    }
    for name, files in archives.items():
        pack(RESULT / name, files)
    save(RESULT / "provenance.json", dict(raw={str(p.relative_to(WORK)):digest(p) for p in raw},
         banks={p.name:digest(p) for p in banks}, freeze_sha256=digest(RESULT / "freeze.json"),
         archives={p:digest(RESULT / p) for p in archives}))


def oracle_point(y0, c0, y1, c1, budget):
    """Optimize a two-action mixture when correctness and lengths are known."""
    first = (c0 < c1) | ((c0 == c1) & (y0 >= y1))
    initial_accuracy = np.where(first, y0, y1)
    remaining = (budget - np.minimum(c0, c1).mean()) * len(y0)
    if remaining < 0:
        raise ValueError("The cheapest oracle actions exceed the budget")
    # Each upgrade buys one correct answer. Take the least expensive upgrades first.
    upgrades = np.sort(np.abs(c1-c0)[initial_accuracy < np.maximum(y0, y1)])
    before = np.cumsum(upgrades, dtype=float) - upgrades
    fractions = np.clip((remaining - before) / upgrades, 0, 1)
    cost_at_max = np.where(y0 == y1, np.minimum(c0, c1), np.where(y0 > y1, c0, c1))
    return np.array([(initial_accuracy.sum()+fractions.sum())/len(y0), np.maximum(y0,y1).mean(), cost_at_max.mean()])


def oracle_table():
    from data import PREFIX
    freeze = load(RESULT / "freeze.json")
    rows = []
    for split, label in COHORTS.items():
        result = load(RESULT / f"results-{split}.json")
        with np.load(RESULT / f"scores-{split}.npz") as d:
            ys, yb, ts, tb = d["outcomes"].astype(float).T
            entry = d["enriched_entry"]
        cost_b = 5*tb
        budget = result["budget"]
        unrestricted = oracle_point(ys, ts, yb, cost_b, budget)
        calibration = freeze["calibration"]["mixdev" if split == "mixtest" else "dev"]["enriched_combined"]
        reachable = []
        for z, config in zip(entry, calibration, strict=True):
            early = z > config["cut"][0][0]
            can_restart = ~early & (ts > PREFIX)
            y0, c0 = np.where(early, yb, ys), np.where(early, cost_b, ts)
            reachable.append(oracle_point(y0, c0, np.where(can_restart, yb, y0),
                                          np.where(can_restart, cost_b + PREFIX, c0), budget))
        for name, point in (("entry", unrestricted), ("checkpoint_given_frozen_entry", np.mean(reachable, axis=0))):
            rows.append(dict(cohort=label, decision=name, budget=budget, oracle_accuracy=point[0],
                             unconstrained_accuracy=point[1], minimum_cost_for_unconstrained_accuracy=point[2]))
    write_csv("oracle-bounds.csv", rows)


def development_objectives():
    from scipy.special import expit, log_expit
    from data import CBIG, PREFIX
    from mix_native import PRICE
    actors = list(load(RESULT / "freeze.json")["actors"])
    rows = []
    for split in ("dev", "mixdev"):
        with np.load(RESULT / f"scores-{split}.npz") as data:
            ys, yb, ts, tb = data["outcomes"].astype(float).T
            for name in ["prior_entry", "prior_prompt", "prior_last", "prior_trajectory", *actors]:
                kind = name.rsplit("_", 1)[1]
                late = kind != "entry"
                eligible = ts > PREFIX if late else np.ones(len(ts), bool)
                z = np.atleast_2d(data[name].astype(float))[:, eligible]
                z0 = data["prior_" + kind][eligible].astype(float)
                p = expit(z)
                accuracy = ys[eligible] + p*(yb-ys)[eligible]
                cost = ts[eligible] + p*(5*tb-ts+PREFIX*late)[eligible]
                kl = p*(log_expit(z)-log_expit(z0)) + (1-p)*(log_expit(-z)-log_expit(-z0))
                reward = accuracy-PRICE*cost/CBIG
                rows.append(dict(development=split, actor=name, n=int(eligible.sum()), large_probability=p.mean(),
                                 accuracy=accuracy.mean(), cost=cost.mean(), reward=reward.mean(), kl=kl.mean(),
                                 regularized_objective=(reward-0.02*kl).mean()))
    write_csv("development-objectives.csv", rows)


def results_tables():
    operating, contrasts, probes = [], [], []
    for part, label in COHORTS.items():
        data = load(RESULT / f"results-{part}.json")
        for arm, row in data["systems"].items():
            operating.append(dict(cohort=label, policy=arm, n=data["n"], cost=data["budget"], accuracy=row["accuracy"],
                low=row["ci95"][0], high=row["ci95"][1], early=row["early"], late=row["late"],
                rescue=row.get("rescue",""), harm=row.get("harm",""), disagreement_auc=row.get("disagreement_auc",""),
                fixed_cost=row.get("deployment_cost",""), fixed_accuracy=row.get("deployment_accuracy",""),
                raw_cost=row.get("raw_cost",""), raw_accuracy=row.get("raw_accuracy","")))
        for row in data["comparisons"]:
            contrasts.append(dict(cohort=label, first=row["first"], second=row["second"], difference=row["estimate"],
                                  low=row["ci95"][0], high=row["ci95"][1], holm_p=row.get("holm_p","")))
        for view, record in load(RESULT / f"probes-{part}.json")["views"].items():
            for worker in ("small", "large"):
                r = record[worker]
                probes.append(dict(cohort=label, view=view, worker=worker, brier=r["brier"], auc=r["auc"],
                                   brier_improvement=r["brier_improvement"], low=r["improvement_ci95"][0],
                                   high=r["improvement_ci95"][1], disagreement_gain_auc=record["disagreement_gain_auc"],
                                   gain_auc_delta=record["gain_auc_improvement"], gain_auc_delta_low=record["gain_auc_improvement_ci95"][0],
                                   gain_auc_delta_high=record["gain_auc_improvement_ci95"][1],
                                   cost_spearman=record["cost_spearman"]))
    write_csv("operating-points.csv", operating)
    write_csv("contrasts.csv", contrasts)
    write_csv("worker-state-probes.csv", probes)


def figure(sampled):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    published = load(RESULT / "results-mixtest.json")
    rows = {r["recipe"]: r for r in sampled if r["stage"] == "entry"}
    recipes = ["historical", "historical_enriched", "expanded", "enriched"]
    with plt.rc_context({"font.family":"DejaVu Serif", "font.size":8, "axes.titlesize":9, "axes.titleweight":"bold",
                         "axes.spines.top":False, "axes.spines.right":False, "pdf.fonttype":42, "axes.linewidth":0.65}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 2.8), layout="constrained")
        left.set_title("(a) Composition of RL training draws", loc="left")
        offset = np.zeros(len(recipes))
        for key, label, color in (("both_correct","Both correct","#b5c5d4"),("large_only","7B only","#2478a8"),
                                 ("small_only","1.5B only","#c9651b"),("both_wrong","Both wrong","#555e63")):
            values = np.array([rows[recipe][key]*100 for recipe in recipes])
            left.barh(range(len(recipes)), values, left=offset, height=0.54, color=color, label=label)
            offset += values
        left.set(yticks=range(4), yticklabels=["Historical","Historical, enriched","Expanded","Expanded, enriched"], xlim=(0,100),
                 ylim=(3.55,-0.6), xlabel="Share of entry training draws (%)")
        left.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5,-0.21), frameon=False, fontsize=7)
        right.set_title("(b) Equal-cost Numina accuracy", loc="left")
        labels = ["Enriched − expanded", "Expanded − historical", "Trajectory − prompt state", "Combined − gateway"]
        right.axvline(0, color="#555555", ls="--", lw=0.75)
        for i, row in enumerate(published["comparisons"][:4]):
            lo, hi = 100*np.array(row["ci95"])
            right.plot([lo,hi],[i,i],color="#315977",lw=1.3)
            right.scatter(100*row["estimate"],i,s=23,color="#086c91",zorder=3)
        right.set(yticks=range(4), yticklabels=labels, ylim=(3.6,-0.65),
                  xlabel="Accuracy difference (pp), paired 95% interval")
        right.xaxis.set_major_locator(MaxNLocator(nbins=5))
        right.grid(axis="x", lw=0.4, alpha=0.35)
        fig.savefig(RESULT / "diverse-routing.pdf", metadata={"CreationDate":None}, bbox_inches="tight")
        fig.savefig(RESULT / "diverse-routing.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        diagnostics = load(RESULT / "probes-mixtest.json")
        views = [("confidence","Token surprisal"), ("hidden","Hidden states"), ("trajectory","States + surprisal")]
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.6), layout="constrained")
        left.set_title("(a) Predicting worker correctness", loc="left")
        for worker, color, shift, label in (("small","#2478a8",-0.12,"1.5B"),("large","#c9651b",0.12,"7B")):
            for i,(k,_) in enumerate(views):
                r=diagnostics["views"][k][worker]
                lo,hi=100*np.array(r["improvement_ci95"])
                left.plot([lo,hi],[i+shift,i+shift],color=color,lw=1.2)
                left.scatter(100*r["brier_improvement"],i+shift,s=21,color=color,label=label if i==0 else None)
        left.axvline(0,color="#555555",ls="--",lw=0.75)
        left.set(yticks=range(len(views)),yticklabels=[v for _,v in views],ylim=(2.65,-0.65),
                 xlabel="Reduction in Brier score × 100")
        left.legend(loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2,frameon=False,fontsize=7)
        right.set_title("(b) Routing at equal cost", loc="left")
        pairs=[("enriched_combined_last","enriched_combined_prompt","Last window − prompt"),
               ("enriched_combined","enriched_combined_prompt","Trajectory − prompt"),
               ("enriched_combined","enriched_combined_last","Trajectory − last window")]
        by_pair={(r["first"],r["second"]):r for r in published["comparisons"]}
        for i,(a,b,_) in enumerate(pairs):
            r=by_pair[a,b]
            lo,hi=100*np.array(r["ci95"])
            right.plot([lo,hi],[i,i],color="#315977",lw=1.3)
            right.scatter(100*r["estimate"],i,color="#086c91",s=23)
        right.axvline(0,color="#555555",ls="--",lw=0.75)
        right.set(yticks=range(3),yticklabels=[p[2] for p in pairs],ylim=(2.6,-0.65),
                  xlabel="Combined accuracy difference (pp)")
        for ax in (left,right):
            ax.grid(axis="x",lw=0.4,alpha=0.35)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        fig.savefig(RESULT / "worker-state-signals.pdf",metadata={"CreationDate":None},bbox_inches="tight")
        fig.savefig(RESULT / "worker-state-signals.png",dpi=220,bbox_inches="tight")
        plt.close(fig)


def paper_table():
    data = load(RESULT / "results-mixtest.json")
    systems = data["systems"]
    lines = [r"\begin{table}[h]\centering\small",
             r"\caption{Accuracy (\%) on 2,400 previously unused Numina problems. All entries use the same weighted output budget. Each row shares the supervised initializer and each RL recipe uses five seeds.}",
             r"\begin{tabular}{lrrr}\toprule",
             r"Policy initialization or RL sampling recipe & Gateway alone & Checkpoint alone & Combined\\\midrule"]
    for key, label in (("prior","Supervised initializer"), ("historical","Historical MATH/GSM8K mix"),
                       ("historical_enriched","Historical, outcome-enriched"),
                       ("expanded","Expanded source mix"), ("enriched","Outcome-enriched"),
                       ("corrected","Enriched, importance-corrected")):
        vals = [100*systems[f"{key}_{a}"]["accuracy"] for a in ("gateway","handoff","combined")]
        lines.append(label + " & " + " & ".join(f"{v:.2f}" for v in vals) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}\end{table}", ""])
    (RESULT / "study-table.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["box-audit", "box-sensitivity", "archive", "report"])
    phase = ap.parse_args().phase
    if phase == "box-audit":
        strict_box_audit()
    elif phase == "box-sensitivity":
        heldout_box_sensitivity()
    elif phase == "archive":
        collect_artifacts()
    else:
        results_tables()
        oracle_table()
        development_objectives()
        figure(training_profile())
        paper_table()
