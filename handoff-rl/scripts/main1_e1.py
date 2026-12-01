"""E1: build the supervised warm-up data.

For each of the 4,000 seeded TRAIN questions, generate small alone, big alone, and
the big model continuing from the small answer cut at 25/50/75%. Then label each
question with the hindsight-cheapest CORRECT option at c_b = 5.

The small model runs offline on GPU 1; the big model runs through the frozen
server on GPU 0, so both GPUs are busy and neither waits on the other's weights.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    BIG_MODEL, CUTS, C_BIG_BIG, C_BIG_SMALL, MARKER, MAX_TOKENS, RAW, RUNS,
    SEED_WARMUP_SUBSET, SERVER_URL, SMALL_MODEL, build_llm, chat_prefix, cut_prefix,
    guard_gpu, load_split, log_sampling, read_jsonl, score_answer, write_jsonl,
)

N_PER = 2000
SERVER_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": MAX_TOKENS}


def server_complete(prompts, label, batch=32):
    """Completions from the frozen 7B, with an exact generated-token count.

    logprobs=0 is requested so each choice carries its own token list: the
    response's `usage` block is per-request, not per-choice, so with a batched
    prompt there is no other way to get a per-question token count, and the cost
    rule needs one. Detokenise-then-retokenise would be close but not exact.
    """
    body = dict(SERVER_SAMPLING)
    body["logprobs"] = 0
    print(f"[SAMPLING/server/{label}] first request: "
          f"{ {'model': 'big', **body} }", flush=True)
    out, t0 = [], time.time()
    for s in range(0, len(prompts), batch):
        r = requests.post(f"{SERVER_URL}/v1/completions", timeout=3600,
                          json={"model": "big", "prompt": prompts[s:s + batch], **body})
        r.raise_for_status()
        d = r.json()
        for c in sorted(d["choices"], key=lambda c: c["index"]):
            lp = c.get("logprobs") or {}
            ntok = len(lp.get("tokens") or [])
            out.append({"text": c["text"], "tokens": ntok,
                        "finish": c.get("finish_reason")})
        el = time.time() - t0
        print(f"[PROGRESS] done={len(out)} total={len(prompts)}  "
              f"({len(out)/max(el,1e-9):.1f}/s)", flush=True)
    bad = sum(1 for o in out if not o["tokens"])
    if bad:
        print(f"[WARN] {bad} completions came back with no token list", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math"], required=True)
    ap.add_argument("--n", type=int, default=N_PER)
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    rows = load_split(args.dataset, "train")
    rng = np.random.default_rng(SEED_WARMUP_SUBSET)
    idx = sorted(rng.choice(len(rows), size=args.n, replace=False).tolist())
    sub = [rows[i] for i in idx]
    print(f"[SETUP] {args.dataset}: {len(sub)} TRAIN questions, seed {SEED_WARMUP_SUBSET}",
          flush=True)

    stok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    btok = AutoTokenizer.from_pretrained(BIG_MODEL)

    # --- small alone, offline on GPU 1 ---
    llm = build_llm(SMALL_MODEL)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    log_sampling(sp, llm, "offline-small")
    sp_prompts = [chat_prefix(stok, r["question"]) for r in sub]
    souts = llm.generate(sp_prompts, sp, use_tqdm=False)
    small = [{"text": o.outputs[0].text, "ids": list(o.outputs[0].token_ids),
              "tokens": len(o.outputs[0].token_ids)} for o in souts]
    del llm
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()
    print(f"[STAGE] small alone done, mean tokens "
          f"{sum(s['tokens'] for s in small)/len(small):.1f}", flush=True)

    # --- big alone, through the server ---
    big_prompts = [chat_prefix(btok, r["question"]) for r in sub]
    big = server_complete(big_prompts, "big-alone")

    # --- the three cuts, through the server ---
    cuts = {}
    for c in CUTS:
        pr, info = [], []
        for r, s in zip(sub, small):
            ptext, how = cut_prefix(stok, s["ids"], c / 100.0)
            ntok = len(stok(ptext, add_special_tokens=False)["input_ids"]) if ptext else 0
            pr.append(chat_prefix(btok, r["question"]) + ptext)
            info.append({"prefix": ptext, "how": how, "ntok": ntok})
        outs = server_complete(pr, f"cut{c}")
        cuts[c] = (info, outs)
        print(f"[STAGE] cut {c}% done", flush=True)

    # --- score and label ---
    labels, recs = {"no_handoff": 0, "handoff_mid": 0, "handoff_immediate": 0,
                    "dropped": 0}, []
    big_costs = []
    for i, (r, s, b) in enumerate(zip(sub, small, big)):
        s_ok, _ = score_answer(r["gold"], s["text"])
        b_ok, _ = score_answer(r["gold"], b["text"])
        b_tok = b["tokens"]
        big_costs.append(b_tok * C_BIG_BIG)
        opts = []                                   # (cost, kind, payload)
        if s_ok:
            opts.append((s["tokens"] * C_BIG_SMALL, "no_handoff", s["text"]))
        for c in CUTS:
            info, outs = cuts[c]
            full = info[i]["prefix"] + outs[i]["text"]
            c_ok, _ = score_answer(r["gold"], full)
            if c_ok:
                cost = info[i]["ntok"] * C_BIG_SMALL + outs[i]["tokens"] * C_BIG_BIG
                opts.append((cost, "handoff_mid", info[i]["prefix"]))
        if b_ok:
            opts.append((b_tok * C_BIG_BIG, "handoff_immediate", ""))
        if not opts:
            labels["dropped"] += 1
            recs.append({"id": r["id"], "dataset": args.dataset, "gold": r["gold"],
                         "label": "dropped", "target": None,
                         "small_correct": s_ok, "big_correct": b_ok})
            continue
        cost, kind, payload = min(opts, key=lambda t: t[0])
        target = payload if kind == "no_handoff" else payload + MARKER
        labels[kind] += 1
        recs.append({"id": r["id"], "dataset": args.dataset,
                     "question": r["question"], "gold": r["gold"],
                     "label": kind, "target": target, "target_cost": cost,
                     "small_correct": s_ok, "big_correct": b_ok,
                     "small_tokens": s["tokens"], "big_tokens": b_tok})

    p = write_jsonl(RUNS / f"e1_warmup_{args.dataset}.jsonl", recs)
    kept = len(recs) - labels["dropped"]
    print(f"\n[E1/{args.dataset}] n={len(recs)}  kept={kept}  dropped={labels['dropped']}")
    for k in ("no_handoff", "handoff_mid", "handoff_immediate"):
        print(f"  {k:20s} {labels[k]:5d}  {100.0*labels[k]/max(kept,1):6.2f}% of kept")
    cb = float(np.mean(big_costs))
    print(f"[E1/{args.dataset}] mean big-alone cost = {cb:.1f}")
    json.dump({"dataset": args.dataset, "n": len(recs), "kept": kept,
               "labels": labels, "mean_big_alone_cost": cb,
               "seed": SEED_WARMUP_SUBSET},
              open(RUNS / f"e1_summary_{args.dataset}.json", "w"), indent=2)
    print(f"[ALERT] e1 {args.dataset} | kept {kept}, C_big(ds) {cb:.0f}")
    print(f"  -> {p}")


if __name__ == "__main__":
    main()
