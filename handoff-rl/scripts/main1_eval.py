"""Evaluate a handoff-trained small model on DEV: the shared E2/E3 metric set.

The small model generates with "<HANDOFF>" as a stop string. Where it stops at
the marker, the frozen 7B server continues from the prefix (an empty prefix means
it solves from scratch). Nothing about handing off appears in the prompt.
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
    BIG_MODEL, C_BIG_BIG, C_BIG_SMALL, MARKER, MAX_TOKENS, RUNS, SEED_DEV_EVAL,
    SERVER_URL, SMALL_MODEL, build_llm, chat_prefix, guard_gpu, load_split,
    log_sampling, score_answer, write_jsonl,
)

SERVER_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": MAX_TOKENS,
                   "logprobs": 0}


def server_continue(prompts, batch=32):
    out, t0 = [], time.time()
    print(f"[SAMPLING/server] first request: {{'model':'big', **{SERVER_SAMPLING}}}",
          flush=True)
    for s in range(0, len(prompts), batch):
        r = requests.post(f"{SERVER_URL}/v1/completions", timeout=3600,
                          json={"model": "big", "prompt": prompts[s:s + batch],
                                **SERVER_SAMPLING})
        r.raise_for_status()
        for c in sorted(r.json()["choices"], key=lambda c: c["index"]):
            lp = c.get("logprobs") or {}
            out.append({"text": c["text"], "tokens": len(lp.get("tokens") or [])})
        print(f"[PROGRESS] done={len(out)} total={len(prompts)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math"], required=True)
    ap.add_argument("--adapter", default=None, help="LoRA dir (vLLM LoRA path)")
    ap.add_argument("--model-path", default=None,
                    help="standalone/merged weights; preferred over --adapter")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    rows = load_split(args.dataset, "dev")
    rng = np.random.default_rng(SEED_DEV_EVAL)
    idx = sorted(rng.choice(len(rows), size=min(args.n, len(rows)), replace=False).tolist())
    sub = [rows[i] for i in idx]

    stok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    btok = AutoTokenizer.from_pretrained(BIG_MODEL)
    prompts = [chat_prefix(stok, r["question"]) for r in sub]

    kw = {}
    lora_req = None
    model_id = args.model_path or SMALL_MODEL
    if args.adapter and not args.model_path:
        kw = {"enable_lora": True, "max_lora_rank": 16}
        lora_req = LoRARequest("warmup", 1, args.adapter)
    llm = build_llm(model_id, **kw)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS,
                        stop=[MARKER], include_stop_str_in_output=False)
    log_sampling(sp, llm, "offline-small")
    print(f"[SETUP] model={model_id} adapter={args.adapter} n={len(sub)} stop={[MARKER]}", flush=True)

    outs = llm.generate(prompts, sp, use_tqdm=False,
                        **({"lora_request": lora_req} if lora_req else {}))
    small = []
    for o in outs:
        c = o.outputs[0]
        stopped = (c.finish_reason == "stop" and c.stop_reason == MARKER)
        small.append({"text": c.text, "tokens": len(c.token_ids), "handoff": stopped,
                      "finish": c.finish_reason})
    del llm
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()

    hidx = [i for i, s in enumerate(small) if s["handoff"]]
    print(f"[STAGE] handoffs {len(hidx)}/{len(small)} "
          f"({100.0*len(hidx)/len(small):.2f}%)", flush=True)
    cont = []
    if hidx:
        cp = [chat_prefix(btok, sub[i]["question"]) + small[i]["text"] for i in hidx]
        cont = server_continue(cp)

    cmap = {i: c for i, c in zip(hidx, cont)}
    recs = []
    for i, (r, s) in enumerate(zip(sub, small)):
        if s["handoff"]:
            c = cmap[i]
            answer = s["text"] + c["text"]
            big_tok = c["tokens"]
        else:
            answer, big_tok = s["text"], 0
        ok, note = score_answer(r["gold"], answer)
        recs.append({"id": r["id"], "dataset": args.dataset, "gold": r["gold"],
                     "handoff": s["handoff"],
                     "handoff_at_start": bool(s["handoff"] and not s["text"].strip()),
                     "correct": ok, "score_note": note,
                     "small_tokens": s["tokens"], "big_tokens": big_tok,
                     "cost": s["tokens"] * C_BIG_SMALL + big_tok * C_BIG_BIG,
                     "finish": s["finish"]})
    p = write_jsonl(RUNS / f"eval_{args.run_name}_{args.dataset}.jsonl", recs)
    n = len(recs)
    hr = 100.0 * sum(r["handoff"] for r in recs) / n
    at_start = sum(r["handoff_at_start"] for r in recs)
    acc = 100.0 * sum(r["correct"] for r in recs) / n
    cost = sum(r["cost"] for r in recs) / n
    print(f"\n[EVAL/{args.run_name}/{args.dataset}] n={n} handoff {hr:.2f}% "
          f"(at start {at_start}, mid {sum(r['handoff'] for r in recs)-at_start})")
    print(f"  accuracy {acc:.2f}%  mean cost {cost:.1f}")
    print(f"[ALERT] eval {args.run_name} {args.dataset} | handoff {hr:.1f}% "
          f"acc {acc:.2f} cost {cost:.0f}")
    print(f"  -> {p}")


if __name__ == "__main__":
    main()
