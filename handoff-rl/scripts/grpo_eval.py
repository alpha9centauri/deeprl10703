"""Week 2b C3/C5: evaluate the 1.5B in the TRAINING env with plain HF generate.

Greedy, max_new_tokens 1024, Week 1 prompt and chat template, math-verify scoring.
A LoRA adapter is always attached - untrained for the C3 gate, trained for C5 - so
the two evaluations differ only in the adapter weights.

Raw generations are written before anything is scored.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import INSTRUCTION, ROOT

SMALL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT = ROOT / "runs" / "grpo-smoke"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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
    ap.add_argument("--tag", required=True, help="eval_untrained / eval_trained")
    ap.add_argument("--adapter", default=None, help="trained adapter dir; else untrained LoRA")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    guard_gpu()
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from math_verify import parse, verify

    tok = AutoTokenizer.from_pretrained(SMALL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"[ADAPTER] loaded trained adapter from {args.adapter}", flush=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS,
            task_type="CAUSAL_LM"))
        print("[ADAPTER] fresh untrained LoRA attached", flush=True)
    model.eval()

    rows = [json.loads(l) for l in open(OUT / "eval_200.jsonl")]
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": f"{r['question']}\n{INSTRUCTION}"}],
        tokenize=False, add_generation_prompt=True) for r in rows]

    results, t0 = [], time.time()
    print(f"[PROGRESS] done=0 total={len(rows)}", flush=True)
    for s in range(0, len(rows), args.batch_size):
        batch, bp = rows[s: s + args.batch_size], prompts[s: s + args.batch_size]
        enc = tok(bp, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        for r, g in zip(batch, gen):
            txt = tok.decode(g, skip_special_tokens=True)
            n = int((g != (tok.pad_token_id or tok.eos_token_id)).sum())
            results.append({"id": r["id"], "gold": r["gold"], "output": txt,
                            "gen_tokens": n})
        json.dump(results, open(OUT / f"{args.tag}_raw.json", "w"))
        print(f"[PROGRESS] done={len(results)} total={len(rows)}", flush=True)
        el = time.time() - t0
        print(f"[RATE] {len(results)/el:.2f} q/s, elapsed {el/60:.1f} min", flush=True)

    n_ok = 0
    for r in results:
        try:
            p = parse(r["output"])
            r["correct"] = bool(p) and bool(verify(parse("\\boxed{" + str(r["gold"]) + "}"), p))
        except Exception:
            r["correct"] = False
        n_ok += r["correct"]
    json.dump(results, open(OUT / f"{args.tag}_scored.json", "w"))
    acc = 100.0 * n_ok / len(results)
    print(f"[DONE] {args.tag}: {n_ok}/{len(results)} = {acc:.2f}%  "
          f"mean tokens {sum(r['gen_tokens'] for r in results)/len(results):.1f}")
    print(f"[ALERT] {args.tag} finished | accuracy {acc:.2f}% on {len(results)} questions")


if __name__ == "__main__":
    main()
