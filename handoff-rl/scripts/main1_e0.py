"""E0: is the served 7B the same model we measure offline, and will it continue
an assistant turn rather than starting a new one?

The server is driven through /v1/completions with the chat template applied on
this side, not /v1/chat/completions. That is deliberate and is the whole point of
the continuation check: a raw completion lets us end the prompt in the middle of
the assistant turn, which a chat request cannot express.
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
    BIG_MODEL, MARKER, MAX_TOKENS, RUNS, SEED_DEV_EVAL, SERVER_URL, chat_prefix,
    guard_gpu, load_split, log_sampling, score_answer, write_jsonl,
)

N_REF, N_CONT = 200, 20
# explicit on every request; the server also runs with --generation-config vllm
SERVER_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": MAX_TOKENS,
                   "seed": None, "stop": None}


def server_complete(prompts, label, **over):
    body = dict(SERVER_SAMPLING); body.update(over)
    first = {"model": "big", "prompt": prompts[0], **body}
    print(f"[SAMPLING/server] first request: "
          f"{ {k: v for k, v in first.items() if k != 'prompt'} }", flush=True)
    out = []
    B = 32
    for s in range(0, len(prompts), B):
        r = requests.post(f"{SERVER_URL}/v1/completions", timeout=1800,
                          json={"model": "big", "prompt": prompts[s:s + B], **body})
        r.raise_for_status()
        d = r.json()
        for c in sorted(d["choices"], key=lambda c: c["index"]):
            out.append({"text": c["text"],
                        "tokens": d["usage"]["completion_tokens"] // len(d["choices"]),
                        "finish": c.get("finish_reason")})
        print(f"[PROGRESS] done={len(out)} total={len(prompts)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math"], required=True)
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)

    guard_gpu()                       # offline side must be on GPU 1
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from main1_common import build_llm

    rows = load_split(args.dataset, "dev")
    rng = np.random.default_rng(SEED_DEV_EVAL)
    idx = sorted(rng.choice(len(rows), size=N_REF, replace=False).tolist())
    sub = [rows[i] for i in idx]

    tok = AutoTokenizer.from_pretrained(BIG_MODEL)
    prompts = [chat_prefix(tok, r["question"]) for r in sub]

    # --- served ---
    t0 = time.time()
    srv = server_complete(prompts, "ref")
    print(f"[TIME] server {time.time()-t0:.1f}s", flush=True)

    # --- offline, same 200 ---
    llm = build_llm(BIG_MODEL)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    log_sampling(sp, llm, "offline")
    outs = llm.generate(prompts, sp, use_tqdm=False)
    off = [{"text": o.outputs[0].text, "tokens": len(o.outputs[0].token_ids)} for o in outs]

    recs, a_s, a_o = [], 0, 0
    for r, s, o in zip(sub, srv, off):
        cs, _ = score_answer(r["gold"], s["text"])
        co, _ = score_answer(r["gold"], o["text"])
        a_s += cs; a_o += co
        recs.append({"id": r["id"], "gold": r["gold"], "server_correct": cs,
                     "offline_correct": co, "server_tokens": s["tokens"],
                     "offline_tokens": o["tokens"],
                     "identical_text": s["text"] == o["text"]})
    n = len(recs)
    acc_s, acc_o = 100.0 * a_s / n, 100.0 * a_o / n
    agree = 100.0 * sum(r["server_correct"] == r["offline_correct"] for r in recs) / n
    ident = 100.0 * sum(r["identical_text"] for r in recs) / n
    write_jsonl(RUNS / f"e0_ref_{args.dataset}.jsonl", recs)

    # --- continuation check: 20 Week 1-style assistant prefixes ---
    cont_prompts, cont_meta = [], []
    for r in sub[:N_CONT]:
        base = chat_prefix(tok, r["question"])
        prefix = "Let me work through this step by step.\n\nStep 1:"
        cont_prompts.append(base + prefix)
        cont_meta.append({"id": r["id"], "prefix": prefix})
    cont = server_complete(cont_prompts, "cont", max_tokens=160)
    started_new_turn = sum(1 for c in cont
                           if "<|im_start|>" in c["text"] or c["text"].lstrip().startswith("system"))
    json.dump({"n": N_CONT, "started_new_turn": started_new_turn,
               "examples": [{"prefix": m["prefix"], "continuation": c["text"][:400]}
                            for m, c in list(zip(cont_meta, cont))[:2]]},
              open(RUNS / f"e0_continuation_{args.dataset}.json", "w"), indent=2)

    print(f"\n[E0/{args.dataset}] server {acc_s:.2f}%  offline {acc_o:.2f}%  "
          f"diff {acc_s-acc_o:+.2f} pts  (gate 2.0)")
    print(f"[E0/{args.dataset}] per-question correctness agreement {agree:.1f}%, "
          f"identical text {ident:.1f}%")
    print(f"[E0/{args.dataset}] continuation: {N_CONT-started_new_turn}/{N_CONT} "
          f"continued the assistant turn, {started_new_turn} started a new one")
    print(f"[ALERT] e0 {args.dataset} | server {acc_s:.2f} offline {acc_o:.2f} "
          f"diff {acc_s-acc_o:+.2f}")
    print(f"[E0/{args.dataset}] GATE {'PASS' if abs(acc_s-acc_o) <= 2.0 else 'FAIL'}")


if __name__ == "__main__":
    main()
