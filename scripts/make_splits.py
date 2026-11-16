"""Build the train / dev / test protocol both datasets have been missing. CPU only.

Everything through Week 4 was measured on one split per dataset, with router
thresholds cross-fitted on two halves of that same split. Cross-fitting keeps a
rule from judging a question it was tuned on, but it is a workaround for having no
dev set, and it leaves nothing held out for a final claim. It also cannot support
the proposal's RL work, where a decision model has to be trained on one split and
reported on another.

Three splits per dataset, with one job each:

    train   fitting only -- GRPO, router coefficients, policy learning
    dev     every selection decision -- thresholds, lambda, operating points,
            hyperparameters, which definition to use
    test    final numbers only, read once per claim, never selected on

Sizes come from tables/w4_power.csv rather than convention. Resolving a 1-point
difference at 80% power needs n >= 7.849 * p_d / delta^2, and the comparisons that
matter run p_d = 0.033 (GSM8K router vs big alone) to 0.074 (MATH ceiling vs big),
so a test set that can support those claims needs roughly 2,600-5,800 questions.
The old sets, at 1319 and 500, cannot.

Pools, and why each test set comes from where it does:

    GSM8K   7,473 train questions, of which 512 were used for the Week 2b GRPO
            smoke test. The canonical 1,319-question test split is small and has
            been looked at repeatedly, so test is drawn from the train pool
            instead; GSM8K train and test are constructed the same way, so this
            costs nothing but has to be stated.
    MATH    7,500 train and 5,000 test. All 500 MATH-500 questions sit in the test
            split and none in train, so train/dev come from the train pool and
            test is the remaining 4,500 test questions -- the real test
            distribution, and a superset of the MATH-500 the old results use.

The two original sets are kept frozen and unused here. They stay the anchor for
comparing against published numbers, which the new splits cannot do.

MATH gold answers are extracted from each solution's final \\boxed{}, since the
hendrycks_math release carries no answer field. That extractor reproduces all 500
of MATH-500's curated answers as exact strings; main() re-checks this and aborts if
it ever stops holding.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, write_jsonl
from trunc_agreement import boxed

from datasets import load_dataset

SPLIT_SEED = 10703                 # the course number; fixed once, never swept
OUT = DATA / "splits"
SUBJECTS = ("algebra", "counting_and_probability", "geometry",
            "intermediate_algebra", "number_theory", "prealgebra", "precalculus")

# train and dev are matched across datasets; test takes what the pool allows
SIZES = {"gsm8k": {"train": 2500, "dev": 1500},
         "math": {"train": 2500, "dev": 1500}}


def gsm8k_pool():
    """GSM8K train, ids matching grpo_data.py so the recorded 512 stay traceable."""
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rows = []
    for i, ex in enumerate(ds):
        ans = ex["answer"]
        if "####" not in ans:
            raise ValueError(f"gsm8k train row {i} has no '####' marker")
        rows.append({"id": f"gsm8k-train-{i:05d}", "dataset": "gsm8k",
                     "question": ex["question"],
                     "gold": ans.split("####")[-1].strip().replace(",", ""),
                     "level": None, "subject": None})
    return rows


def math_pool(split):
    """Hendrycks MATH, indexed over subjects in fixed order so ids are stable."""
    rows = []
    for subj in SUBJECTS:
        d = load_dataset("EleutherAI/hendrycks_math", subj)[split]
        for j, ex in enumerate(d):
            gold = boxed(ex["solution"])
            if gold is None:
                continue               # no extractable answer; cannot be scored
            gold = " ".join(gold.split())   # one gold carries a newline in \text{}
            rows.append({"id": f"math-{split}-{len(rows):05d}", "dataset": "math",
                         "question": ex["problem"], "gold": gold,
                         "level": ex.get("level"), "subject": ex.get("type"),
                         "source_subject": subj, "source_index": j})
    return rows


def check_math_extractor():
    """The gold extractor must still reproduce MATH-500's curated answers."""
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    sol = {}
    for subj in SUBJECTS:
        for ex in load_dataset("EleutherAI/hendrycks_math", subj)["test"]:
            sol[ex["problem"].strip()] = ex["solution"]
    norm = lambda t: " ".join(str(t).split())
    bad = 0
    for ex in m500:
        got = boxed(sol.get(ex["problem"].strip(), ""))
        bad += (got is None or norm(got) != norm(ex["answer"]))
    if bad:
        raise SystemExit(f"gold extractor disagrees with MATH-500 on {bad}/500 "
                         f"answers; the split golds cannot be trusted")
    print(f"gold extractor reproduces all {len(m500)} MATH-500 answers exactly")


def assign(rows, sizes, rng, force_train=(), strata=None):
    """Split `rows` into named groups, keeping duplicate questions together.

    Exact-duplicate question text is assigned as one unit, so the same question
    never lands on both sides of a fit. `force_train` ids are pinned to train
    whatever the draw, which is how the Week 2b GRPO questions stay in train.
    `strata` is a key function; each stratum is split in the same proportions so
    the level mix does not drift between splits. Rounding each stratum's share
    independently can land a split a row or two off its nominal size, which is
    why MATH train comes out at 2501 rather than 2500.
    """
    by_text = {}
    for r in rows:
        by_text.setdefault(r["question"].strip(), []).append(r)
    groups = list(by_text.values())

    forced = {g_i for g_i, g in enumerate(groups)
              if any(r["id"] in set(force_train) for r in g)}

    out = {name: [] for name in list(sizes) + ["test"]}
    buckets = {}
    for g_i, g in enumerate(groups):
        key = strata(g[0]) if strata else None
        buckets.setdefault(key, []).append(g_i)

    total = len(groups)
    for key in sorted(buckets, key=str):
        idx = buckets[key]
        share = len(idx) / total
        rng.shuffle(idx)
        # forced groups first, so they land in train
        idx.sort(key=lambda i: i not in forced)
        at = 0
        for name, n in sizes.items():
            want = int(round(n * share))
            take = idx[at:at + want]
            at += want
            for i in take:
                out[name].extend(groups[i])
        for i in idx[at:]:
            out["test"].extend(groups[i])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    check_math_extractor()
    manifest = {"split_seed": SPLIT_SEED, "datasets": {}}

    # ---------------------------------------------------------------- GSM8K
    grpo = json.loads((Path(__file__).resolve().parents[1] /
                       "grpo_logs" / "subsets.json").read_text())
    pinned = grpo["train_ids"]
    pool = gsm8k_pool()
    rng = np.random.default_rng(SPLIT_SEED)
    g = assign(pool, SIZES["gsm8k"], rng, force_train=pinned)

    # ----------------------------------------------------------------- MATH
    mtrain = math_pool("train")
    mtest = math_pool("test")
    m500 = {ex["problem"].strip() for ex in
            load_dataset("HuggingFaceH4/MATH-500", split="test")}
    held = [r for r in mtest if r["question"].strip() not in m500]
    rng = np.random.default_rng(SPLIT_SEED)
    m = assign(mtrain, SIZES["math"], rng, strata=lambda r: r["level"])
    # MATH test is the whole remaining test pool, not a draw from train
    m_reserve = m.pop("test")
    m["test"] = held

    for name, splits, extra in (("gsm8k", g, {}),
                                ("math", m, {"train_pool_reserve": len(m_reserve)})):
        rec = {"splits": {}, **extra}
        seen = {}
        for sp, rows in splits.items():
            p = write_jsonl(OUT / f"{name}_{sp}.jsonl", rows)
            rec["splits"][sp] = {"n": len(rows), "file": p.name,
                                 "ids": [r["id"] for r in rows]}
            print(f"{name:6s} {sp:5s} {len(rows):5d} -> {p}")
            for r in rows:
                t = r["question"].strip()
                if t in seen and seen[t] != sp:
                    raise SystemExit(f"{name}: a question appears in both "
                                     f"{seen[t]} and {sp}")
                seen[t] = sp
        manifest["datasets"][name] = rec

    # ------------------------------------------------------------- the checks
    print()
    pinned_in_train = sum(r["id"] in set(pinned) for r in g["train"])
    print(f"GSM8K: {pinned_in_train}/{len(pinned)} Week 2b GRPO train questions "
          f"are in the new train split")
    if pinned_in_train != len(pinned):
        raise SystemExit("GRPO smoke-test questions leaked out of train; any claim "
                         "about that run would be contaminated")

    canon = {json.loads(l)["question"].strip()
             for l in (DATA / "gsm8k_test.jsonl").read_text().splitlines()}
    for sp, rows in g.items():
        overlap = sum(r["question"].strip() in canon for r in rows)
        print(f"GSM8K {sp:5s} overlap with the canonical 1319 test set: {overlap}")
        if overlap:
            raise SystemExit(f"GSM8K {sp} overlaps the frozen test set")

    for sp, rows in m.items():
        overlap = sum(r["question"].strip() in m500 for r in rows)
        print(f"MATH  {sp:5s} overlap with MATH-500: {overlap}")
        if overlap:
            raise SystemExit(f"MATH {sp} overlaps the frozen MATH-500 set")

    print()
    for name, splits in (("gsm8k", g), ("math", m)):
        lv = {}
        for sp, rows in splits.items():
            c = {}
            for r in rows:
                c[r["level"]] = c.get(r["level"], 0) + 1
            lv[sp] = {k: round(100.0 * v / len(rows), 1) for k, v in
                      sorted(c.items(), key=lambda kv: str(kv[0]))}
        if any(k is not None for sp in lv for k in lv[sp]):
            print(f"{name} level mix by split (%):")
            for sp, c in lv.items():
                print(f"  {sp:5s} {c}")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nwrote {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
