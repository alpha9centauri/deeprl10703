"""Week 2b C4: GRPO smoke test on the 1.5B. Feasibility, not a results run.

Reward is 1 if the final \\boxed{} answer verifies against the gold answer, else 0.
Nothing else is in the reward.

"4 prompts per step, 8 samples per prompt" maps onto TRL as generation_batch_size =
prompts x num_generations, with per_device_train_batch_size dividing that batch into
micro-batches that fit. Dropping to 2 prompts per step is the first OOM fallback and
num_generations 4 the second, as instructed; whichever ran is recorded in
run_config.json next to the adapter.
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
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--run-name", default="grpo-smoke")
    ap.add_argument("--use-vllm", action="store_true")
    args = ap.parse_args()

    guard_gpu()
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from math_verify import parse, verify

    tok = AutoTokenizer.from_pretrained(SMALL)
    rows = [json.loads(l) for l in open(OUT / "train_512.jsonl")]
    ds = Dataset.from_list([
        {"prompt": [{"role": "user", "content": f"{r['question']}\n{INSTRUCTION}"}],
         "gold": r["gold"]} for r in rows])

    def reward_correct(completions, gold, **kw):
        out = []
        for c, g in zip(completions, gold):
            text = c[0]["content"] if isinstance(c, list) else c
            try:
                p = parse(text)
                ok = bool(p) and bool(verify(parse("\\boxed{" + str(g) + "}"), p))
            except Exception:
                ok = False
            out.append(1.0 if ok else 0.0)
        return out

    gen_batch = args.prompts_per_step * args.num_generations
    cfg = GRPOConfig(
        output_dir=str(OUT / "trainer"),
        run_name=args.run_name,
        learning_rate=2e-5,
        beta=0.04,                       # KL weight, set explicitly
        temperature=0.9,
        num_generations=args.num_generations,
        generation_batch_size=gen_batch,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=gen_batch // args.micro_batch,
        max_completion_length=512,
        max_steps=args.max_steps,
        logging_steps=1,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        report_to="wandb",
        log_completions=False,
        use_vllm=args.use_vllm,
        **({"vllm_mode": "colocate"} if args.use_vllm else {}),
    )
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                          target_modules=TARGETS, task_type="CAUSAL_LM")

    os.environ.setdefault("WANDB_PROJECT", "handoff-rl")
    torch.cuda.reset_peak_memory_stats()
    trainer = GRPOTrainer(model=SMALL, reward_funcs=reward_correct, args=cfg,
                          train_dataset=ds, peft_config=peft_cfg)
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30

    adapter = OUT / f"adapter_{args.run_name}"
    trainer.model.save_pretrained(str(adapter))
    hist = trainer.state.log_history
    json.dump(hist, open(OUT / f"log_history_{args.run_name}.json", "w"), indent=2)
    json.dump({"prompts_per_step": args.prompts_per_step,
               "num_generations": args.num_generations,
               "generation_batch_size": gen_batch,
               "per_device_train_batch_size": args.micro_batch,
               "gradient_accumulation_steps": gen_batch // args.micro_batch,
               "max_steps": args.max_steps, "use_vllm": args.use_vllm,
               "wall_seconds": wall, "seconds_per_step": wall / max(args.max_steps, 1),
               "peak_allocated_gib": peak, "peak_reserved_gib": reserved},
              open(OUT / f"run_config_{args.run_name}.json", "w"), indent=2)
    print(f"[DONE] {args.run_name}: {args.max_steps} steps in {wall/60:.1f} min "
          f"({wall/max(args.max_steps,1):.1f} s/step)")
    print(f"[DONE] peak allocated {peak:.2f} GiB, peak reserved {reserved:.2f} GiB")
    print(f"[DONE] adapter -> {adapter}")
    print(f"[ALERT] {args.run_name} finished | {args.max_steps} steps, "
          f"{wall/max(args.max_steps,1):.1f} s/step, peak {reserved:.2f} GiB reserved")


if __name__ == "__main__":
    main()
