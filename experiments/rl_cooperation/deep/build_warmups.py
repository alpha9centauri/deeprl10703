"""Build the deep RL inputs from E1's cache: the train split, three warm-ups, the RL pool.

    .venv/bin/python deep/build_warmups.py

As preregistered in prereg/PREREG_DEEP.md. MATH train is split once, by a permutation
with seed 20261202, into a 1,000-question warm-up subset and a 1,500-question RL pool, so
no policy is trained by RL on questions it was imitation-trained on.

  W_R  the marker alone where the 1.5B is wrong and the 7B right, else the 1.5B's answer
  W_S  E1's stopping policy S3 at lambda 0.3: the 1.5B's answer up to the last line break
       at or before where S3 hands off, then the marker
  W_0  the 1.5B's own answer everywhere, the same exposure as W_R without handoffs

Rows are in the shape the vendored warm-up trainer reads: question, target, label.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "e1"))
from common import DATA, MODELS, read_jsonl, split_path, write_jsonl
from env import NEVER, STEP, build
import policies as P
from run import embeddings, scored

MARKER = "<HANDOFF>"
SPLIT_SEED = 20261202
N_WARMUP = 1000
S3_HP, S3_LAMBDA = (0.1, 2), 0.3
OUT = DATA / "deep"


def cut_at_line_break(tok, text, t):
    """The answer up to the last line break at or before its t-th token."""
    head = tok.decode(tok(text, add_special_tokens=False)["input_ids"][:t])
    brk = head.rfind("\n")
    return head[:brk + 1] if brk > 0 else ""


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS["small"])

    questions = {r["id"]: r for r in read_jsonl(split_path("math", "train"))}
    small = {r["id"]: r for r in scored("full", "small", "train")}
    large = {r["id"]: r for r in scored("full", "large", "train")}
    ids = sorted(questions)
    order = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    warmup = [ids[i] for i in order[:N_WARMUP]]
    pool = [ids[i] for i in order[N_WARMUP:]]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split.json").write_text(json.dumps({"seed": SPLIT_SEED, "warmup": warmup,
                                                "pool": pool}, indent=1))

    # E1's stopping policy, refit exactly as run.py fitted it, decisions on train
    env = build(*(scored("full", m, "train") for m in ("small", "large")),
                c_big=5.0 * np.mean([r["gen_tokens"] for r in large.values()]))
    qm = P.QuestionModel().fit(embeddings("full", "train", env.ids), env)
    scaler = P.TrajScaler().fit(env)
    s3 = P.S3LongstaffSchwartz(*S3_HP).fit(env, qm.train_prior, scaler, S3_LAMBDA)
    stop = dict(zip(env.ids, s3(env, qm.train_prior)))

    sets = {"W_R": [], "W_S": [], "W_0": []}
    for i in warmup:
        q, own = questions[i]["question"], small[i]["output"]
        rescue = (not small[i]["correct"]) and large[i]["correct"]
        sets["W_R"].append({"id": i, "question": q, "label": "handoff_start" if rescue else "self",
                            "target": MARKER if rescue else own})
        sets["W_0"].append({"id": i, "question": q, "label": "self", "target": own})
        k = stop[i]
        if k == NEVER:
            sets["W_S"].append({"id": i, "question": q, "label": "self", "target": own})
        else:
            head = cut_at_line_break(tok, own, k * STEP) if k > 0 else ""
            sets["W_S"].append({"id": i, "question": q, "target": head + MARKER,
                                "label": "handoff_mid" if head else "handoff_start"})
    for name, rows in sets.items():
        write_jsonl(OUT / f"{name}.jsonl", rows)

    write_jsonl(OUT / "pool.jsonl", [
        {"id": i, "question": questions[i]["question"], "gold": questions[i]["gold"],
         "level": questions[i].get("level"), "big_correct": large[i]["correct"],
         "big_tokens": large[i]["gen_tokens"], "big_text": large[i]["output"]}
        for i in pool])

    print(f"split: warm-up {len(warmup)}, RL pool {len(pool)}, overlap {len(set(warmup) & set(pool))}")
    for name, rows in sets.items():
        labels = {}
        for r in rows:
            labels[r["label"]] = labels.get(r["label"], 0) + 1
        print(f"  {name}: " + ", ".join(f"{k} {v} ({100 * v / len(rows):.1f}%)"
                                         for k, v in sorted(labels.items())))
    mids = [r for r in sets["W_S"] if r["label"] == "handoff_mid"]
    if mids:
        lens = [len(tok(r["target"], add_special_tokens=False)["input_ids"]) for r in mids]
        print(f"  W_S mid-solution targets: median {int(np.median(lens))} tokens before the marker")


if __name__ == "__main__":
    main()
