"""Week 3: does sample agreement survive truncating the samples to N tokens?

CPU only. Works entirely from results/raw/small-samples4-*.jsonl, which holds the
4 sampled answers per question as full text with a recorded token count each.

Agreement is the best predictor this project has of "the Week 1 greedy small answer
is right" (AUC 0.8666-0.9412), but each sample is charged in full, so a router
using it starts above most budgets. The question is whether a truncated sample
still carries the signal.

Truncating saved text is a faithful simulation of generating with max_tokens = N:
decoding is autoregressive, so a prefix does not depend on the cap. The cost
charged here is therefore the cost a real system would pay,
sum over the k samples of min(N, sample length).

A truncated sample has usually not reached its \\boxed{} answer, so agreement has
to be redefined. Five scores, all fixed in PREREG_week3.md before this ran:

  boxed_strict    the shipped definition on truncated text; the control
  last_number     the last numeric literal in the prefix vs the greedy answer
  pairwise_self   do the k prefixes agree with EACH OTHER (never sees greedy)
  prefix_overlap  token 5-gram Jaccard against the greedy answer's own prefix
  length_only     fraction of the k samples that finished within N; uses no
                  agreement information at all, and is here because truncation
                  makes "did this finish" an implicit feature and finishing early
                  correlates with being right

Amendment 1 adds two more, because the small model opens with an enumerated plan
so `last_number` mostly picks up a list marker ("1.", "Step 1:") at small N:

  last_equals_number   the last number directly following an `=` sign, which in
                       chain-of-thought arithmetic is where a computed result goes
  pairwise_self_equals pairwise_self using that same `=` extractor

AUC is threshold-free, so nothing here is fitted and nothing needs cross-fitting.
"""
import itertools
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASETS, RAW, SCORED, SMALL_MODEL, TABLES, read_jsonl
from features import boxed_span

from math_verify import parse, verify
from sklearn.metrics import roc_auc_score

NS = (25, 50, 100, 150, 200, 300, None)      # None = the full sample
KS = (2, 3, 4)
DEFS = ("boxed_strict", "last_number", "last_equals_number", "pairwise_self",
        "pairwise_self_equals", "prefix_overlap", "length_only")
NGRAM = 5

# A plain numeric literal: optional sign, thousands separators, optional decimals.
NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
NUM_RE = re.compile(NUM)
# The same, but only where it directly follows an `=` (a computed result).
EQ_NUM_RE = re.compile(r"=\s*(" + NUM + r")")


def boxed(text):
    """Contents of the final \\boxed{...}, or None. Unbalanced braces -> None,
    which is what a truncation cutting through `\\boxed{42` produces."""
    sp = boxed_span(text)
    return None if sp is None or sp[1] <= sp[0] else text[sp[0]:sp[1]]


def last_number(text):
    """The last plain numeric literal in the text, or None."""
    m = NUM_RE.findall(text)
    return m[-1].replace(",", "") if m else None


def last_equals_number(text):
    """The last number directly following an `=`, or None (Amendment 1)."""
    m = EQ_NUM_RE.findall(text)
    return m[-1].replace(",", "") if m else None


def equivalent(a, b, cache):
    """math-verify equivalence of two answer strings; None never matches."""
    if a is None or b is None:
        return False
    key = (a, b)
    if key in cache:
        return cache[key]
    try:
        r = bool(verify(parse("\\boxed{" + a + "}"), parse("\\boxed{" + b + "}")))
    except Exception:
        r = False
    cache[key] = r
    return r


def ngrams(ids, n=NGRAM):
    return {tuple(ids[i:i + n]) for i in range(max(0, len(ids) - n + 1))}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_rows(ds, tok):
    """Per question: the greedy answer, and the 4 samples with re-tokenised ids.

    Cost uses each sample's recorded `gen_tokens`, which is what generation
    actually spent. The re-tokenised ids are used only to cut the text; the two
    agree on length for about 99.7% of rows (tables/w2_logprob_alignment.csv).
    """
    samp = {r["id"]: r for r in read_jsonl(RAW / f"small-samples4-{ds}.jsonl")}
    correct = {r["id"]: bool(r["correct"])
               for r in read_jsonl(SCORED / f"small-{ds}.jsonl")}
    rows = []
    for g in read_jsonl(RAW / f"small-{ds}.jsonl"):
        qid = g["id"]
        rows.append({
            "id": qid,
            "small_correct": correct[qid],
            "greedy_box": boxed(g["output"]),
            "greedy_ids": tok(g["output"], add_special_tokens=False)["input_ids"],
            "samples": [
                {"ids": tok(s["text"], add_special_tokens=False)["input_ids"],
                 "gen_tokens": s["gen_tokens"]}
                for s in samp[qid]["samples"]
            ],
        })
    return rows


def scores_for(row, n, tok, cache):
    """Per-sample pieces needed by every definition, at truncation n."""
    gbox = row["greedy_box"]
    gpref = set(ngrams(row["greedy_ids"] if n is None else row["greedy_ids"][:n]))
    out = []
    for s in row["samples"]:
        ids = s["ids"] if n is None else s["ids"][:n]
        text = tok.decode(ids, skip_special_tokens=True)
        out.append({
            "boxed_agree": equivalent(gbox, boxed(text), cache),
            "num": last_number(text),
            "eqnum": last_equals_number(text),
            "overlap": jaccard(gpref, ngrams(ids)),
            "finished": s["gen_tokens"] <= (10 ** 9 if n is None else n),
            "cost": s["gen_tokens"] if n is None else min(n, s["gen_tokens"]),
        })
    for p in out:
        p["num_agree"] = equivalent(gbox, p["num"], cache)
        p["eqnum_agree"] = equivalent(gbox, p["eqnum"], cache)
    return out


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)

    out = []
    for ds in DATASETS:
        rows = load_rows(ds, tok)
        y = [r["small_correct"] for r in rows]
        print(f"{ds}: {len(rows)} questions, "
              f"{sum(len(r['samples']) for r in rows)} samples", flush=True)
        cache = {}
        for n in NS:
            per = [scores_for(r, n, tok, cache) for r in rows]
            for k in KS:
                cols = {d: [] for d in DEFS}
                cost = []
                for ps in per:
                    p = ps[:k]
                    cost.append(sum(x["cost"] for x in p))
                    cols["boxed_strict"].append(
                        sum(x["boxed_agree"] for x in p) / k)
                    cols["last_number"].append(sum(x["num_agree"] for x in p) / k)
                    cols["last_equals_number"].append(
                        sum(x["eqnum_agree"] for x in p) / k)
                    cols["prefix_overlap"].append(sum(x["overlap"] for x in p) / k)
                    cols["length_only"].append(sum(x["finished"] for x in p) / k)
                    pairs = list(itertools.combinations(range(k), 2))
                    cols["pairwise_self"].append(
                        sum(equivalent(p[i]["num"], p[j]["num"], cache)
                            for i, j in pairs) / len(pairs))
                    cols["pairwise_self_equals"].append(
                        sum(equivalent(p[i]["eqnum"], p[j]["eqnum"], cache)
                            for i, j in pairs) / len(pairs))
                for d in DEFS:
                    s = cols[d]
                    if n is None and d == "length_only":
                        continue          # degenerate: every sample has finished
                    auc = (float(roc_auc_score(y, s))
                           if len(set(s)) > 1 else float("nan"))
                    out.append({
                        "dataset": ds, "definition": d,
                        "n_tokens": "full" if n is None else n, "k": k,
                        "auc_greedy_small_is_right": round(auc, 4),
                        "mean_score": round(sum(s) / len(s), 4),
                        "mean_extra_tokens": round(sum(cost) / len(cost), 1),
                        "n": len(rows),
                    })
            print(f"  N={'full' if n is None else n:>4}  done "
                  f"({len(cache)} cached equivalence checks)", flush=True)

    df = pd.DataFrame(out)
    df.to_csv(TABLES / "w3_trunc_agreement_auc.csv", index=False)
    print(f"\nwrote {TABLES / 'w3_trunc_agreement_auc.csv'}  ({len(df)} rows)")
    for ds in DATASETS:
        print(f"\n=== {ds}, k=4 ===")
        p = df[(df.dataset == ds) & (df.k == 4)].pivot(
            index="n_tokens", columns="definition",
            values="auc_greedy_small_is_right")
        print(p.to_string())


if __name__ == "__main__":
    main()
