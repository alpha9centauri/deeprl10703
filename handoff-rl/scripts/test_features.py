"""Router 2 features for the Week 5 DEV and TEST splits.

Week 2's rule, kept: the features must describe exactly the answer whose
correctness the router is judged against, so where a 1.5B answer already exists
it is SCORED rather than regenerated.

  --mode score     TEST. Scores the saved self-routing 1.5B outputs
                   (results/raw/sr-refsmall-*.jsonl) by replaying prompt ids +
                   the recorded generated ids with prompt_logprobs=0, so the
                   log-prob of every generated token is read off the prompt.
                   The prompt is assembled from TOKEN IDS, never by re-
                   tokenising concatenated text, which could merge the boundary
                   and shift every log-prob by one position.
  --mode generate  DEV. No saved 1.5B text exists for these questions, so it is
                   generated greedily with logprobs attached in one pass; the
                   target the router is fitted on is that same text's score.

Seven features, as Week 2 defined them: mean_logprob, min_logprob,
boxed_mean_logprob, gen_tokens, has_boxed, hit_cap, question_tokens.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    MAX_TOKENS, ROOT, SMALL_MODEL, chat_prefix, guard_gpu, load_split,
    log_sampling, read_jsonl, score_answer, write_jsonl,
)

OUT = ROOT / "results" / "features"
RAW = ROOT / "results" / "raw"
CHUNK = 32


def boxed_span(text):
    """Character span of the contents of the final \\boxed{...}, or None."""
    m = "\\boxed{"
    i = text.rfind(m)
    if i < 0:
        return None
    start, depth = i + len(m), 1
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return (start, j)
    return None            # unbalanced braces: treated as no box


def token_offsets(tok, ids, text):
    pieces = tok.batch_decode([[i] for i in ids])
    if "".join(pieces) != text:
        pieces, prev = [], ""
        for k in range(len(ids)):
            cur = tok.decode(ids[: k + 1])
            pieces.append(cur[len(prev):]); prev = cur
    offs, pos = [], 0
    for p in pieces:
        offs.append((pos, pos + len(p))); pos += len(p)
    return offs


def featurise(tok, rid, text, ids, lps, hit_cap, qtok):
    vals = [x for x in lps if x is not None]
    span = boxed_span(text)
    bx = None
    if span and span[1] > span[0]:
        offs = token_offsets(tok, ids, text)
        inside = [lp for (a, b), lp in zip(offs, lps)
                  if lp is not None and a < span[1] and b > span[0]]
        if inside:
            bx = sum(inside) / len(inside)
    return {"id": rid,
            "mean_logprob": float(sum(vals) / len(vals)) if vals else 0.0,
            "min_logprob": float(min(vals)) if vals else 0.0,
            "boxed_mean_logprob": bx,          # filled per dataset below
            "gen_tokens": len(ids),
            "has_boxed": int(bx is not None),
            "hit_cap": int(hit_cap),
            "question_tokens": qtok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--mode", choices=["score", "generate"], required=True)
    ap.add_argument("--n", type=int, default=None, help="dev: subsample size")
    ap.add_argument("--seed-dev", type=int, default=None)
    args = ap.parse_args()

    guard_gpu()
    import numpy as np
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    rows = load_split(args.dataset, args.split)
    if args.n:
        rng = np.random.default_rng(args.seed_dev)
        idx = sorted(rng.choice(len(rows), size=min(args.n, len(rows)),
                                replace=False).tolist())
        rows = [rows[i] for i in idx]
    print(f"[SETUP] {args.dataset} {args.split} n={len(rows)} mode={args.mode}",
          flush=True)

    feats, targets = [], []
    if args.mode == "generate":
        llm = LLM(model=SMALL_MODEL, dtype="bfloat16", generation_config="vllm",
                  gpu_memory_utilization=0.85, max_model_len=4096)
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, logprobs=0)
        log_sampling(sp, llm, "offline-small")
        outs = llm.generate([chat_prefix(tok, r["question"]) for r in rows], sp,
                            use_tqdm=False)
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            ids = list(c.token_ids)
            lps = [c.logprobs[k][t].logprob if c.logprobs else None
                   for k, t in enumerate(ids)]
            ok, _ = score_answer(r["gold"], c.text)
            feats.append(featurise(tok, r["id"], c.text, ids, lps,
                                   c.finish_reason == "length",
                                   len(tok(r["question"])["input_ids"])))
            targets.append({"id": r["id"], "small_correct": bool(ok),
                            "small_tokens": len(ids)})
    else:
        saved = {r["id"]: r for r in read_jsonl(RAW / f"sr-refsmall-{args.dataset}.jsonl")}
        scored = {r["id"]: r for r in
                  read_jsonl(ROOT / "results" / "scored" / f"sr-refsmall-{args.dataset}.jsonl")}
        # prompt_logprobs materialises a distribution over the whole vocabulary for
        # every prompt token in a step, so the prefill batch is capped and the KV
        # reservation lowered or the engine OOMs. These bound work in flight only.
        llm = LLM(model=SMALL_MODEL, dtype="bfloat16", generation_config="vllm",
                  gpu_memory_utilization=0.60, max_num_batched_tokens=2048,
                  enforce_eager=True, max_model_len=4096)
        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
        log_sampling(sp, llm, "offline-small")
        for s in range(0, len(rows), CHUNK):
            batch = rows[s:s + CHUNK]
            reqs, meta = [], []
            for r in batch:
                sv = saved[r["id"]]
                pid = tok(chat_prefix(tok, r["question"]),
                          add_special_tokens=False)["input_ids"]
                gid = list(sv["gen_token_ids"])
                reqs.append({"prompt_token_ids": pid + gid})
                meta.append((r, sv, len(pid), gid))
            outs = llm.generate(reqs, sp, use_tqdm=False)
            for o, (r, sv, npro, gid) in zip(outs, meta):
                pl = o.prompt_logprobs
                lps = [None if pl[npro + k] is None else pl[npro + k][t].logprob
                       for k, t in enumerate(gid)]
                feats.append(featurise(tok, r["id"], sv["output"], gid, lps,
                                       sv["finish_reason"] == "length",
                                       len(tok(r["question"])["input_ids"])))
                targets.append({"id": r["id"],
                                "small_correct": bool(scored[r["id"]]["correct"]),
                                "small_tokens": sv["gen_tokens"]})
            if (s // CHUNK) % 20 == 0:
                print(f"  scored {min(s + CHUNK, len(rows))}/{len(rows)}", flush=True)

    df = pd.DataFrame(feats)
    # Week 2's rule for a missing or empty box: lowest value seen on that dataset
    lo = df["boxed_mean_logprob"].min()
    nmiss = int(df["boxed_mean_logprob"].isna().sum())
    df["boxed_mean_logprob"] = df["boxed_mean_logprob"].fillna(lo)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"w5_{args.split}_{args.dataset}"
    df.to_csv(OUT / f"{tag}.csv", index=False)
    write_jsonl(OUT / f"{tag}_target.jsonl", targets)
    print(f"[DONE] {tag}: {len(df)} rows, {nmiss} with no box (filled {lo:.4f})")
    print(f"[ALERT] features {tag} n={len(df)} no_box={nmiss}")


if __name__ == "__main__":
    main()
