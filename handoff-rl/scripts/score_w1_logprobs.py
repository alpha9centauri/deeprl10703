"""Week 2 step 2 (amended): get log-probs for the WEEK 1 small-model outputs by
scoring them, not by regenerating them.

For each question the prompt is the exact Week 1 input (same chat template, same
user message) followed by the exact Week 1 output, and vLLM is asked for
prompt_logprobs=0 with max_tokens=1. The log-prob of every token in the output
part is read off the prompt.

The prompt is assembled from TOKEN IDS - the chat prefix's ids followed by Week 1's
recorded gen_token_ids - rather than by re-tokenising concatenated text. Re-
tokenising could merge the boundary between the prompt's trailing newline and the
first output token, which would shift every log-prob by one position. Building from
ids makes the alignment exact by construction. The re-tokenisation count check that
step 3 asks for is computed separately, in consistency_check_w2.py, and reported.

GPU safety is identical to run_gen.py: CUDA_VISIBLE_DEVICES must be exactly "1".
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DATA,
    MAX_MODEL_LEN,
    RAW,
    SMALL_MODEL,
    chat_prefix,
    read_jsonl,
    write_jsonl,
)

CHUNK = 64


def guard_gpu():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != "1":
        raise SystemExit(f"refusing to run: CUDA_VISIBLE_DEVICES={cvd!r}, must be '1'")
    import torch
    n = torch.cuda.device_count()
    if n != 1:
        raise SystemExit(f"refusing to run: {n} visible CUDA devices, must be exactly 1")
    print(f"[GPU] CUDA_VISIBLE_DEVICES={cvd}, visible devices={n}, "
          f"name={torch.cuda.get_device_name(0)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "math500"], required=True)
    ap.add_argument("--source-run", required=True, help="Week 1 raw run to score")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--max-questions", type=int, default=None)
    # prompt_logprobs materialises a distribution over the whole 151k vocabulary for
    # every prompt token in a step, so the prefill batch has to be capped and the KV
    # reservation lowered or the engine OOMs. These knobs only bound how much work is
    # in flight at once; the log-prob of a token given its prefix does not depend on
    # them. Generation settings proper (greedy, prompt, chat template) are unchanged.
    ap.add_argument("--gpu-mem-util", type=float, default=0.60)
    ap.add_argument("--max-num-batched-tokens", type=int, default=1024)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    args = ap.parse_args()

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    qs = {r["id"]: r["question"] for r in read_jsonl(
        DATA / ("gsm8k_test.jsonl" if args.dataset == "gsm8k" else "math500_test.jsonl"))}
    src = read_jsonl(RAW / f"{args.source_run}.jsonl")
    if args.max_questions:
        src = src[: args.max_questions]

    prompts, meta, skipped = [], [], []
    for r in src:
        pre = tok(chat_prefix(tok, qs[r["id"]]), add_special_tokens=False)["input_ids"]
        out_ids = list(r["gen_token_ids"])
        ids = pre + out_ids
        if len(ids) + 1 > MAX_MODEL_LEN:
            skipped.append((r["id"], len(ids)))
            continue
        prompts.append({"prompt_token_ids": ids})
        meta.append({"id": r["id"], "n_prefix": len(pre), "n_out": len(out_ids),
                     "out_ids": out_ids})
    if skipped:
        print(f"[WARN] {len(skipped)} question(s) exceed max_model_len and were "
              f"skipped: {skipped[:5]}", flush=True)

    llm = LLM(model=SMALL_MODEL, max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=args.gpu_mem_util,
              max_num_batched_tokens=args.max_num_batched_tokens,
              max_num_seqs=args.max_num_seqs,
              enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)

    out_path = RAW / f"{args.run_name}.jsonl"
    results, t0, total = [], time.time(), len(prompts)
    print(f"[PROGRESS] done=0 total={total}", flush=True)
    for s in range(0, total, CHUNK):
        outs = llm.generate(prompts[s: s + CHUNK], sp, use_tqdm=False)
        for m, o in zip(meta[s: s + CHUNK], outs):
            pl = o.prompt_logprobs
            lps, ranks = [], []
            for k in range(m["n_prefix"], m["n_prefix"] + m["n_out"]):
                entry = pl[k] if pl and k < len(pl) else None
                tid = m["out_ids"][k - m["n_prefix"]]
                if entry and tid in entry:
                    lps.append(entry[tid].logprob)
                    ranks.append(entry[tid].rank)
                else:
                    lps.append(None)
                    ranks.append(None)
            results.append({"id": m["id"], "n_prefix": m["n_prefix"],
                            "n_out": m["n_out"], "gen_logprobs": lps,
                            "gen_ranks": ranks})
        write_jsonl(out_path, results)
        done = len(results)
        el = time.time() - t0
        print(f"[PROGRESS] done={done} total={total}", flush=True)
        print(f"[RATE] {done/el:.2f} q/s, elapsed {el/60:.1f} min", flush=True)

    wall = time.time() - t0
    top1 = sum(1 for r in results for x in r["gen_ranks"] if x == 1)
    tot = sum(len(r["gen_ranks"]) for r in results)
    print(f"[DONE] {args.run_name}: {len(results)} rows -> {out_path}")
    print(f"[DONE] wall {wall/60:.1f} min; tokens scored {tot}; rank-1 share "
          f"{100.0*top1/max(tot,1):.2f}%")
    print(f"[ALERT] {args.run_name} finished | {len(results)} rows, "
          f"wall {wall/60:.1f} min, rank-1 {100.0*top1/max(tot,1):.2f}%")


if __name__ == "__main__":
    main()
