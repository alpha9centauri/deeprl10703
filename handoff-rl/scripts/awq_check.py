"""Week 2b C7: 4-bit AWQ 7B memory and accuracy check. Measurement only.

Runs the AWQ build of Qwen2.5-7B-Instruct in vLLM at gpu_memory_utilization 0.40 on
the 200 GRPO eval questions with Week 1 generation settings, and records peak GPU
memory. Peak memory is sampled with `nvidia-smi -i 1` from a background thread,
because vLLM V1 runs its engine in a subprocess whose allocations torch's own
counters in this process would not see.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MAX_MODEL_LEN, MAX_TOKENS, RAW, ROOT, chat_prefix, write_jsonl

OUT = ROOT / "runs" / "grpo-smoke"
AWQ = "Qwen/Qwen2.5-7B-Instruct-AWQ"


class PeakMemory(threading.Thread):
    """Poll GPU 1 only. GPU 0 is never queried."""

    def __init__(self, period=2.0):
        super().__init__(daemon=True)
        self.period, self.peak, self._stop = period, 0, threading.Event()

    def run(self):
        while not self._stop.wait(self.period):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "-i", "1", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10)
                self.peak = max(self.peak, int(out.stdout.strip().splitlines()[0]))
            except Exception:
                pass

    def stop(self):
        self._stop.set()


def guard_gpu():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != "1":
        raise SystemExit(f"refusing to run: CUDA_VISIBLE_DEVICES={cvd!r}, must be '1'")
    import torch
    if torch.cuda.device_count() != 1:
        raise SystemExit("refusing to run: more than one visible CUDA device")
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-mem-util", type=float, default=0.40)
    ap.add_argument("--run-name", default="awq7b-eval200")
    args = ap.parse_args()

    df = subprocess.run(["df", "-h", "/data_new"], capture_output=True, text=True)
    print("[DISK]\n" + df.stdout, flush=True)

    guard_gpu()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(OUT / "eval_200.jsonl")]
    tok = AutoTokenizer.from_pretrained(AWQ)
    prompts = [chat_prefix(tok, r["question"]) for r in rows]

    mon = PeakMemory()
    mon.start()
    t0 = time.time()
    llm = LLM(model=AWQ, max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=args.gpu_mem_util)
    load_s = time.time() - t0
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    print(f"[PROGRESS] done=0 total={len(rows)}", flush=True)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    wall = time.time() - t0
    mon.stop()
    time.sleep(2.5)

    results = []
    for r, p, o in zip(rows, prompts, outs):
        c = o.outputs[0]
        results.append({"id": r["id"], "gold": r["gold"], "prompt": p,
                        "output": c.text, "gen_tokens": len(c.token_ids),
                        "finish_reason": c.finish_reason, "full_answer": c.text,
                        "dataset": "gsm8k", "level": None, "subject": None,
                        "run_name": args.run_name, "mode": "baseline", "model": AWQ,
                        "cut": None})
    write_jsonl(RAW / f"{args.run_name}.jsonl", results)
    print(f"[PROGRESS] done={len(results)} total={len(rows)}", flush=True)
    print(f"[DONE] raw -> {RAW/(args.run_name + '.jsonl')}")
    print(f"[DONE] load {load_s:.1f}s, total wall {wall:.1f}s")
    print(f"[MEM] peak GPU 1 memory during the run: {mon.peak} MiB "
          f"({mon.peak/1024:.2f} GiB) at gpu_memory_utilization={args.gpu_mem_util}")
    json.dump({"peak_mib": mon.peak, "gpu_mem_util": args.gpu_mem_util,
               "load_seconds": load_s, "wall_seconds": wall},
              open(OUT / f"{args.run_name}_memory.json", "w"), indent=2)
    print(f"[ALERT] {args.run_name} finished | peak {mon.peak} MiB, "
          f"{len(results)} questions")


if __name__ == "__main__":
    main()
