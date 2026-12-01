"""E1 stage B: all frozen-7B work, split across every available server, then
labelling with parallel scoring.

Both GPUs host a 7B server, and requests are dispatched across them by a thread
pool, so the two cards saturate instead of one card working while the other
idles. Scoring is the other serial bottleneck -- 16,000 math-verify calls -- so
it runs in a process pool across the box's cores.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    BIG_MODEL, CUTS, C_BIG_BIG, C_BIG_SMALL, MARKER, MAX_TOKENS, RUNS, SMALL_MODEL,
    chat_prefix, cut_prefix, read_jsonl, score_answer, write_jsonl,
)

SAMPLING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": MAX_TOKENS, "logprobs": 0}
CHUNK = 16          # prompts per HTTP request
INFLIGHT = 4        # concurrent requests per server


MODEL_CTX = 4096
CTX_MARGIN = 8


def post(url, prompts, max_tokens):
    body = dict(SAMPLING)
    body["max_tokens"] = max_tokens
    for attempt in range(4):
        try:
            r = requests.post(f"{url}/v1/completions", timeout=3600,
                              json={"model": "big", "prompt": prompts, **body})
            r.raise_for_status()
            d = r.json()
            out = []
            for c in sorted(d["choices"], key=lambda c: c["index"]):
                lp = c.get("logprobs") or {}
                out.append({"text": c["text"], "tokens": len(lp.get("tokens") or [])})
            return out
        except Exception as e:
            if attempt == 3:
                raise
            print(f"[WARN] {url} attempt {attempt+1}: {type(e).__name__}; retrying",
                  flush=True)
            time.sleep(5)


def dispatch(prompts, servers, label, tok):
    """Run every prompt across all servers, preserving order.

    A 75% cut of a long MATH answer can push the prompt past 2,048 tokens, and
    prompt + max_tokens must stay inside the 4,096 context or the server rejects
    the request outright. max_tokens is capped per chunk from its longest prompt
    rather than left at 2,048.
    """
    plen = [len(tok(q, add_special_tokens=False)["input_ids"]) for q in prompts]
    jobs = [(i, prompts[i:i + CHUNK],
             max(16, MODEL_CTX - max(plen[i:i + CHUNK]) - CTX_MARGIN))
            for i in range(0, len(prompts), CHUNK)]
    capped = sum(1 for _, _, m in jobs if m < MAX_TOKENS)
    if capped:
        print(f"[CTX] {capped}/{len(jobs)} chunks capped below {MAX_TOKENS} "
              f"to fit the {MODEL_CTX}-token context", flush=True)
    results = [None] * len(prompts)
    done = [0]
    t0 = time.time()
    print(f"[SAMPLING/server/{label}] first request: "
          f"{ {'model': 'big', **SAMPLING} }", flush=True)
    print(f"[DISPATCH] {label}: {len(prompts)} prompts, {len(jobs)} chunks, "
          f"{len(servers)} servers x {INFLIGHT} in flight", flush=True)

    def work(job):
        i, chunk, mt = job
        url = servers[(i // CHUNK) % len(servers)]
        out = post(url, chunk, mt)
        results[i:i + len(out)] = out
        done[0] += len(out)
        if (i // CHUNK) % 20 == 0:
            el = time.time() - t0
            print(f"[PROGRESS] done={done[0]} total={len(prompts)} "
                  f"({done[0]/max(el,1e-9):.1f}/s)", flush=True)
        return None

    with ThreadPoolExecutor(max_workers=len(servers) * INFLIGHT) as ex:
        list(ex.map(work, jobs))
    el = time.time() - t0
    print(f"[DISPATCH] {label} finished: {len(prompts)} in {el/60:.1f} min "
          f"({len(prompts)/max(el,1e-9):.1f}/s)", flush=True)
    assert all(r is not None for r in results), f"{label}: missing results"
    return results


def _score(t):
    gold, answer = t
    ok, _ = score_answer(gold, answer)
    return ok


def score_many(pairs, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_score, pairs, chunksize=64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--servers", required=True, help="comma-separated base URLs")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    servers = [s.strip() for s in args.servers.split(",") if s.strip()]
    from transformers import AutoTokenizer
    stok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    btok = AutoTokenizer.from_pretrained(BIG_MODEL)

    for url in servers:
        requests.get(f"{url}/v1/models", timeout=30).raise_for_status()
    print(f"[SETUP] {len(servers)} servers reachable: {servers}", flush=True)

    summary = {}
    from collections import Counter
    for ds in ("gsm8k", "math"):
        done_f = RUNS / f"e1_warmup_{ds}.jsonl"
        sum_f = RUNS / f"e1_summary_{ds}.json"
        if done_f.exists() and sum_f.exists():
            recs = read_jsonl(done_f)
            kept = sum(1 for r in recs if r["label"] != "dropped")
            prev = json.load(open(sum_f))
            print(f"[SKIP] {ds}: already labelled ({kept} kept) -> {done_f}", flush=True)
            summary[ds] = {"n": len(recs), "kept": kept,
                           "labels": dict(Counter(r["label"] for r in recs)),
                           "mean_big_alone_cost": prev["mean_big_alone_cost"]}
            continue
        small = read_jsonl(RUNS / f"e1a_small_{ds}.jsonl")
        print(f"\n[STAGE] {ds}: {len(small)} questions", flush=True)

        big_prompts = [chat_prefix(btok, r["question"]) for r in small]
        cut_info, cut_prompts = {}, []
        for c in CUTS:
            info = []
            for r in small:
                ptext, how = cut_prefix(stok, r["ids"], c / 100.0)
                ntok = len(stok(ptext, add_special_tokens=False)["input_ids"]) if ptext else 0
                info.append({"prefix": ptext, "how": how, "ntok": ntok})
            cut_info[c] = info
            cut_prompts += [chat_prefix(btok, r["question"]) + i["prefix"]
                            for r, i in zip(small, info)]

        allp = big_prompts + cut_prompts
        res = dispatch(allp, servers, f"{ds}-all", btok)
        n = len(small)
        big = res[:n]
        cuts = {c: res[n * (k + 1): n * (k + 2)] for k, c in enumerate(CUTS)}

        # --- parallel scoring ---
        t0 = time.time()
        pairs = [(r["gold"], r["text"]) for r in small]
        pairs += [(r["gold"], b["text"]) for r, b in zip(small, big)]
        for c in CUTS:
            pairs += [(r["gold"], cut_info[c][i]["prefix"] + cuts[c][i]["text"])
                      for i, r in enumerate(small)]
        flags = score_many(pairs, args.workers)
        s_ok = flags[:n]; b_ok = flags[n:2 * n]
        c_ok = {c: flags[(k + 2) * n:(k + 3) * n] for k, c in enumerate(CUTS)}
        print(f"[SCORE] {len(pairs)} answers in {time.time()-t0:.0f}s "
              f"on {args.workers} workers", flush=True)

        labels = {"no_handoff": 0, "handoff_mid": 0, "handoff_immediate": 0, "dropped": 0}
        recs, big_costs = [], []
        for i, r in enumerate(small):
            big_costs.append(big[i]["tokens"] * C_BIG_BIG)
            opts = []
            if s_ok[i]:
                opts.append((r["tokens"] * C_BIG_SMALL, "no_handoff", r["text"]))
            for c in CUTS:
                if c_ok[c][i]:
                    cost = (cut_info[c][i]["ntok"] * C_BIG_SMALL
                            + cuts[c][i]["tokens"] * C_BIG_BIG)
                    opts.append((cost, "handoff_mid", cut_info[c][i]["prefix"]))
            if b_ok[i]:
                opts.append((big[i]["tokens"] * C_BIG_BIG, "handoff_immediate", ""))
            if not opts:
                labels["dropped"] += 1
                recs.append({"id": r["id"], "dataset": ds, "gold": r["gold"],
                             "label": "dropped", "target": None,
                             "small_correct": s_ok[i], "big_correct": b_ok[i]})
                continue
            cost, kind, payload = min(opts, key=lambda t: t[0])
            recs.append({"id": r["id"], "dataset": ds, "question": r["question"],
                         "gold": r["gold"], "label": kind,
                         "target": payload if kind == "no_handoff" else payload + MARKER,
                         "target_cost": cost, "small_correct": s_ok[i],
                         "big_correct": b_ok[i], "small_tokens": r["tokens"],
                         "big_tokens": big[i]["tokens"]})
            labels[kind] += 1

        p = write_jsonl(RUNS / f"e1_warmup_{ds}.jsonl", recs)
        kept = len(recs) - labels["dropped"]
        cb = float(np.mean(big_costs))
        print(f"[E1/{ds}] n={len(recs)} kept={kept} dropped={labels['dropped']}")
        for k in ("no_handoff", "handoff_mid", "handoff_immediate"):
            print(f"  {k:20s} {labels[k]:5d}  {100.0*labels[k]/max(kept,1):6.2f}% of kept")
        print(f"[E1/{ds}] mean big-alone cost = {cb:.1f}  -> {p}")
        summary[ds] = {"n": len(recs), "kept": kept, "labels": labels,
                       "mean_big_alone_cost": cb}
        json.dump(summary[ds], open(RUNS / f"e1_summary_{ds}.json", "w"), indent=2)

    allcb = [summary[d]["mean_big_alone_cost"] for d in summary]
    c_big = float(np.mean(allcb))
    summary["C_big_overall"] = c_big
    json.dump(summary, open(RUNS / "e1_summary.json", "w"), indent=2)
    print(f"\n[E1] C_big (mean big-alone cost over the 4,000-question subset) = "
          f"{c_big:.1f}")
    print(f"[ALERT] e1 done | C_big {c_big:.0f}")


if __name__ == "__main__":
    main()
