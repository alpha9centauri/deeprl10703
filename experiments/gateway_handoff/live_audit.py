"""Run the frozen combined controller on a fixed sample of MATH development questions."""
import argparse
import sys

import numpy as np

from data import HERE, PREFIX, ROOT, WORK, load, save
from evaluate import committed_freeze
from freeze import file_hash, predictions
from laya_policy import Policy, state_text
from train import Bank, checkpoint, restore

LIVE = WORK / "live"


def setup():
    config = committed_freeze()["arms"]["combined"]
    params = config["configs"][0]
    seed = params["seed"]
    path = checkpoint(seed, "combined", config["step"])
    if file_hash(path) != params["checkpoint_sha256"]:
        raise ValueError("Live checkpoint differs from the development freeze")
    model = Policy()
    model.adapt(seed)
    restore(model, path)
    return model, [c[params["deployment_index"]] for c in params["thresholds"]]


def prepare():
    from data import questions
    model, cut = setup()
    rows = questions("dev")
    index = np.random.default_rng(70106).choice(len(rows), 64, replace=False)
    batch = []
    for i in index:
        row = rows[i]
        entry, _ = model.live(state_text(row,"entry"), "entry")
        batch.append(dict(id=row["id"], question=row["question"], entry=entry, early=bool(entry>cut[0])))
    save(LIVE/"entry.json.gz", batch)


def reconsider():
    model, cut = setup()
    rows = load(LIVE/"entry.json.gz")
    first = {r["id"]: r for r in load(LIVE/"prefix.json.gz")}
    for row in rows:
        if row["early"]:
            continue
        out = first[row["id"]]
        if out["finish"] == "length" and out["tokens"] == PREFIX:
            row.update(prefix=out["text"], prefix_ids=out["ids"])
            value, _ = model.live(state_text(row,"late"), "late")
            row.update(late=bool(value>cut[1]), checkpoint=value)
        elif out["finish"] != "stop":
            raise ValueError("Unexpected prefix finish reason")
    save(LIVE/"routes.json.gz", rows)


def finish():
    from data import questions
    sys.path.insert(0, str(ROOT/"scripts"))
    from score import score_one
    banks = Bank("dev")
    config = committed_freeze()["arms"]["combined"]
    params = config["configs"][0]
    cut = [c[params["deployment_index"]] for c in params["thresholds"]]
    replay = predictions(banks, "dev", params["seed"], "combined", config["step"])
    baseline = {r["id"]:(r, l) for r,l in zip(banks.rows, replay, strict=True)}
    gold = {r["id"]:r["gold"] for r in questions("dev")}
    rows = load(LIVE/"routes.json.gz")
    prefix = {r["id"]:r for r in load(LIVE/"prefix.json.gz")}
    small = {r["id"]:r for r in load(LIVE/"small.json.gz")}
    big = {r["id"]:r for r in load(LIVE/"large.json.gz")}
    for r in rows:
        qid = r["id"]
        s = prefix.get(qid)
        actual = "entry" if r["early"] else ("late" if r.get("late") else "small")
        ts = s["tokens"] if s else 0
        if actual != "small":
            text, tb = big[qid]["text"], big[qid]["tokens"]
        else:
            continuation = small.get(qid)
            if continuation:
                ts += continuation["tokens"]
                text = continuation["full_text"]
            else:
                text = s["text"]
            tb = 0
        correct, note = score_one(gold[qid], text)
        prior,l = baseline[qid]
        path = "entry" if l[0]>cut[0] else ("late" if prior["ts"]>PREFIX and l[1]>cut[1] else "small")
        replay_y = prior["ys"] if path == "small" else prior["yb"]
        replay_cost = prior["ts"] if path == "small" else 5*prior["tb"]+(PREFIX if path=="late" else 0)
        r.update(action=actual, small_tokens=ts, big_tokens=tb, correct=correct, score_note=note,
                 cost=ts+5*tb, answer=text, bank_action=path, bank_correct=replay_y, bank_cost=replay_cost)
    result = dict(n=len(rows), sampling_seed=70106, training_seed=params["seed"],
        paths={k:sum(r["action"]==k for r in rows) for k in ("small","entry","late")},
        accuracy=float(np.mean([r["correct"] for r in rows])), cost=float(np.mean([r["cost"] for r in rows])),
        replay_accuracy=float(np.mean([r["bank_correct"] for r in rows])), replay_cost=float(np.mean([r["bank_cost"] for r in rows])),
        same_path=sum(r["action"]==r["bank_action"] for r in rows), same_correctness=sum(r["correct"]==r["bank_correct"] for r in rows))
    save(HERE/"results/live-audit.json.gz", rows)
    save(HERE/"results/live-summary.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare","reconsider","finish"])
    {"prepare":prepare,"reconsider":reconsider,"finish":finish}[parser.parse_args().phase]()
