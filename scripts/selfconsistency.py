"""Week 4: small-model self-consistency (majority vote). CPU only.

The standard test-time-compute baseline, built from the four samples per question
already in results/raw/small-samples4-*.jsonl. It settles whether routing is worth
building at all: can the small model just be sampled k times and voted up to where
the big one already is?

    vote@k         majority over the first k samples
                   cost = those k samples' tokens
    greedy+vote@k  majority over the greedy answer plus the first k samples
                   cost = greedy tokens + those k samples' tokens

Votes cluster by equivalence rather than string equality, so 0.5 and \\frac{1}{2}
land together. A sample whose answer will not extract abstains, and a question where
every voter abstains counts wrong. Ties go to the earliest voter, which makes vote@2
identical to vote@1 and greedy+vote@1 identical to small alone -- both are checks
that the counting is right, not findings.

Headline rows extract with math-verify over the whole text, which is score.py's
rule, so the greedy re-score reproduces the committed `correct` field and main()
aborts if it does not. A stricter final-\\boxed{} regex is reported alongside as a
robustness check; it disagrees with the shipped scorer on 5 GSM8K and 2 MATH-500
greedy answers. No big-model tokens are spent, so c_b does not enter.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASETS, RAW, SCORED, TABLES, read_jsonl
from trunc_agreement import boxed, equivalent

from math_verify import parse, verify

KS = (1, 2, 3, 4)
VARIANTS = ("vote@k", "greedy+vote@k")
EXTRACTORS = ("math_verify", "boxed_strict")


def mv_parse(text):
    """score.py's extraction: math-verify over the whole text. Falsy = abstain."""
    try:
        p = parse(text)
    except Exception:
        return None
    return p if p else None


def mv_same(a, b):
    """Equivalence of two parsed answers, tried both ways since verify is ordered."""
    for x, y in ((a, b), (b, a)):
        try:
            if verify(x, y):
                return True
        except Exception:
            pass
    return False


def mv_correct(ans, gold_parsed):
    if ans is None or gold_parsed is None:
        return False
    try:
        return bool(verify(gold_parsed, ans))
    except Exception:
        return False


def bx_correct(ans, gold, cache):
    """boxed_strict scoring, mirroring score.py's gold handling."""
    if ans is None:
        return False
    key = ("GOLD", gold, ans)
    if key not in cache:
        try:
            cache[key] = bool(verify(parse("\\boxed{" + str(gold) + "}"),
                                     parse("\\boxed{" + ans + "}")))
        except Exception:
            cache[key] = False
    return cache[key]


def majority(answers, same):
    """Largest cluster under `same`; None if every answer abstains."""
    clusters = []                      # [[representative, count, first_index]]
    for i, a in enumerate(answers):
        if a is None:
            continue
        for c in clusters:
            if same(c[0], a):
                c[1] += 1
                break
        else:
            clusters.append([a, 1, i])
    if not clusters:
        return None
    return max(clusters, key=lambda c: (c[1], -c[2]))[0]


def main():
    rows, per_q = [], []
    for ds in DATASETS:
        greedy = {r["id"]: r for r in read_jsonl(RAW / f"small-{ds}.jsonl")}
        samp = {r["id"]: r for r in read_jsonl(RAW / f"small-samples4-{ds}.jsonl")}
        scored = {r["id"]: r for r in read_jsonl(SCORED / f"small-{ds}.jsonl")}
        qids = sorted(greedy)
        print(f"{ds}: {len(qids)} questions", flush=True)

        bx_cache = {}
        per = {}
        for qid in qids:
            g = greedy[qid]
            texts = [s["text"] for s in samp[qid]["samples"]]
            per[qid] = {
                "gold": g["gold"],
                "gold_parsed": mv_parse("\\boxed{" + str(g["gold"]) + "}"),
                "greedy_tokens": g["gen_tokens"],
                "sample_tokens": [s["gen_tokens"] for s in samp[qid]["samples"]],
                "math_verify": {
                    "greedy": mv_parse(g["full_answer"]),
                    "samples": [mv_parse(t) for t in texts],
                },
                "boxed_strict": {
                    "greedy": boxed(g["output"]),
                    "samples": [boxed(t) for t in texts],
                },
            }

        checks = {}
        for ex in EXTRACTORS:
            if ex == "math_verify":
                agree = sum(mv_correct(p[ex]["greedy"], p["gold_parsed"])
                            == bool(scored[q]["correct"]) for q, p in per.items())
            else:
                agree = sum(bx_correct(p[ex]["greedy"], p["gold"], bx_cache)
                            == bool(scored[q]["correct"]) for q, p in per.items())
            checks[ex] = agree
            flag = "" if agree == len(qids) else "   <- robustness check only"
            print(f"  {ex:12s} greedy re-score matches committed `correct` on "
                  f"{agree}/{len(qids)}{flag}", flush=True)
        if checks["math_verify"] != len(qids):
            raise SystemExit(
                f"math_verify extractor must reproduce the committed scores exactly, "
                f"got {checks['math_verify']}/{len(qids)} on {ds}")

        for ex in EXTRACTORS:
            same = (mv_same if ex == "math_verify"
                    else lambda a, b: equivalent(a, b, bx_cache))
            for variant in VARIANTS:
                for k in KS:
                    ok, cost = 0, 0
                    method = variant.replace("k", str(k))
                    for qid in qids:
                        p = per[qid]
                        votes = list(p[ex]["samples"][:k])
                        c = sum(p["sample_tokens"][:k])
                        if variant == "greedy+vote@k":
                            votes = [p[ex]["greedy"]] + votes
                            c += p["greedy_tokens"]
                        m = majority(votes, same)
                        right = (mv_correct(m, p["gold_parsed"]) if ex == "math_verify"
                                 else bx_correct(m, p["gold"], bx_cache))
                        ok += right
                        cost += c
                        if ex == "math_verify":
                            per_q.append({"dataset": ds, "id": qid, "method": method,
                                          "correct": int(bool(right)), "cost": c})
                    rows.append({
                        "dataset": ds, "extractor": ex,
                        "method": method,
                        "variant": variant, "k": k,
                        "accuracy": round(100.0 * ok / len(qids), 2),
                        "mean_cost": round(cost / len(qids), 1),
                        "n": len(qids),
                        "greedy_rescore_matches": checks[ex],
                    })
                    print(f"  {ex:12s} {rows[-1]['method']:16s} "
                          f"acc {rows[-1]['accuracy']:6.2f}  "
                          f"cost {rows[-1]['mean_cost']:7.1f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "w4_selfconsistency.csv", index=False)
    print(f"\nwrote {TABLES / 'w4_selfconsistency.csv'}")
    pd.DataFrame(per_q).to_csv(TABLES / "w4_vote_percorrect.csv", index=False)
    print(f"wrote {TABLES / 'w4_vote_percorrect.csv'} "
          f"(per-question, math_verify extractor only)")

    ref = pd.read_csv(TABLES / "strategy_points.csv")
    head = df[df.extractor == "math_verify"]
    for ds in DATASETS:
        r = ref[ref.dataset == ds].set_index("strategy")
        big, small = r.loc["big alone"], r.loc["small alone"]
        print(f"\n=== {ds} (extractor: math_verify) ===")
        print(f"  reference: small alone {small.accuracy:.2f} at {small.mean_cost:.1f}"
              f" | big alone {big.accuracy:.2f} at {big.mean_cost:.1f}")
        for _, x in head[head.dataset == ds].iterrows():
            cheaper, better = x.mean_cost < big.mean_cost, x.accuracy > big.accuracy
            verdict = ("BEATS big alone outright" if cheaper and better else
                       "cheaper, less accurate" if cheaper else
                       "more accurate, dearer" if better else
                       "dominated by big alone")
            print(f"  {x.method:16s} {x.accuracy:6.2f} at {x.mean_cost:7.1f}   "
                  f"{verdict:24s} (vs small alone {x.accuracy - small.accuracy:+6.2f})")

    print("\n=== does small-model voting ever reach big-alone accuracy? ===")
    for ds in DATASETS:
        big = ref[(ref.dataset == ds) & (ref.strategy == "big alone")].iloc[0]
        g = head[head.dataset == ds]
        best = g.loc[g.accuracy.idxmax()]
        print(f"  {ds:8s} best vote point {best.method} = {best.accuracy:.2f} at "
              f"{best.mean_cost:.1f}; big alone {big.accuracy:.2f} at "
              f"{big.mean_cost:.1f}  -> gap {best.accuracy - big.accuracy:+.2f} points")


if __name__ == "__main__":
    main()
