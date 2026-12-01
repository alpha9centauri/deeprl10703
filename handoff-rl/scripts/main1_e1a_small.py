"""E1 stage A: small-alone generations for both datasets, cached to disk.

Split out from the server work so that (a) one model load covers both datasets
and (b) a restart of the expensive server stage never regenerates these.
"""
import sys, time, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    MAX_TOKENS, RUNS, SEED_WARMUP_SUBSET, SMALL_MODEL, build_llm, chat_prefix,
    guard_gpu, load_split, log_sampling, write_jsonl,
)

N_PER = 2000


def main():
    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    RUNS.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    llm = build_llm(SMALL_MODEL)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    log_sampling(sp, llm, "offline-small")

    for ds in ("gsm8k", "math"):
        rows = load_split(ds, "train")
        rng = np.random.default_rng(SEED_WARMUP_SUBSET)
        idx = sorted(rng.choice(len(rows), size=N_PER, replace=False).tolist())
        sub = [rows[i] for i in idx]
        t0 = time.time()
        outs = llm.generate([chat_prefix(tok, r["question"]) for r in sub], sp,
                            use_tqdm=False)
        recs = [{"id": r["id"], "dataset": ds, "question": r["question"],
                 "gold": r["gold"], "text": o.outputs[0].text,
                 "ids": list(o.outputs[0].token_ids),
                 "tokens": len(o.outputs[0].token_ids),
                 "finish": o.outputs[0].finish_reason}
                for r, o in zip(sub, outs)]
        p = write_jsonl(RUNS / f"e1a_small_{ds}.jsonl", recs)
        print(f"[DONE] {ds}: {len(recs)} rows, {time.time()-t0:.0f}s, mean tokens "
              f"{sum(r['tokens'] for r in recs)/len(recs):.1f} -> {p}", flush=True)
        print(f"[PROGRESS] done={N_PER} total={N_PER}", flush=True)
    print("[ALERT] e1a small-alone done for both datasets")


if __name__ == "__main__":
    main()
