"""Big-alone reference on the DEV eval subsets, through the frozen server.

No GPU of its own: it only makes HTTP calls, so it can run while a GPU job trains.
Small-alone comes from main1_eval.py with no adapter.
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np, requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    BIG_MODEL, C_BIG_BIG, MAX_TOKENS, RUNS, SEED_DEV_EVAL, chat_prefix, load_split,
    score_answer, write_jsonl,
)

SAMPLING = {"temperature": 0.0, "top_p": 1.0, "logprobs": 0}
CHUNK, INFLIGHT, CTX, MARGIN = 16, 4, 4096, 8


def post(url, prompts, mt):
    for a in range(4):
        try:
            r = requests.post(f"{url}/v1/completions", timeout=3600,
                              json={"model": "big", "prompt": prompts,
                                    "max_tokens": mt, **SAMPLING})
            r.raise_for_status()
            return [{"text": c["text"],
                     "tokens": len((c.get("logprobs") or {}).get("tokens") or [])}
                    for c in sorted(r.json()["choices"], key=lambda c: c["index"])]
        except Exception:
            if a == 3:
                raise
            time.sleep(5)


def _sc(t):
    ok, _ = score_answer(t[0], t[1]); return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--servers", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=96)
    args = ap.parse_args()
    servers = [s.strip() for s in args.servers.split(",") if s.strip()]
    from transformers import AutoTokenizer
    btok = AutoTokenizer.from_pretrained(BIG_MODEL)

    for ds in ("gsm8k", "math"):
        out_f = RUNS / f"devref_big_{ds}_{args.n}.jsonl"
        if out_f.exists():
            print(f"[SKIP] {out_f} exists"); continue
        rows = load_split(ds, "dev")
        rng = np.random.default_rng(SEED_DEV_EVAL)
        idx = sorted(rng.choice(len(rows), size=min(args.n, len(rows)),
                                replace=False).tolist())
        sub = [rows[i] for i in idx]
        prompts = [chat_prefix(btok, r["question"]) for r in sub]
        plen = [len(btok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        jobs = [(i, prompts[i:i+CHUNK],
                 max(16, min(MAX_TOKENS, CTX - max(plen[i:i+CHUNK]) - MARGIN)))
                for i in range(0, len(prompts), CHUNK)]
        res = [None]*len(prompts); t0 = time.time()
        def work(j):
            i, ch, mt = j
            o = post(servers[(i//CHUNK) % len(servers)], ch, mt)
            res[i:i+len(o)] = o
        with ThreadPoolExecutor(max_workers=len(servers)*INFLIGHT) as ex:
            list(ex.map(work, jobs))
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            flags = list(ex.map(_sc, [(r["gold"], o["text"]) for r, o in zip(sub, res)],
                                chunksize=32))
        recs = [{"id": r["id"], "dataset": ds, "gold": r["gold"], "correct": bool(f),
                 "big_tokens": o["tokens"], "cost": o["tokens"]*C_BIG_BIG}
                for r, o, f in zip(sub, res, flags)]
        write_jsonl(out_f, recs)
        acc = 100.0*sum(r["correct"] for r in recs)/len(recs)
        cost = sum(r["cost"] for r in recs)/len(recs)
        print(f"[DEVREF/{ds}] big alone n={len(recs)} acc {acc:.2f}% cost {cost:.1f} "
              f"({time.time()-t0:.0f}s) -> {out_f}", flush=True)


if __name__ == "__main__":
    main()
