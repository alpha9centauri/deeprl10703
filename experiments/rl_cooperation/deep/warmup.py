"""Vendored from handoff-rl/scripts/final1_train.py at fix-rollout-logprobs (0a802be) for
prereg/PREREG_DEEP.md. Changes: targets come from a file (--targets, built by
build_warmups.py), any label beginning with "handoff" counts as a handoff for the gate,
and logs stay local instead of going to W&B. Training is unchanged.

Original docstring follows.

LoRA warm-up on the rescue-aware labels. Same settings as E2.

The prompt carries the normal system message and says nothing about handing off;
the behaviour must come from the targets. Loss on assistant tokens only.
Keeps E2's safeguard: after epoch 1 the held-out handoff rate must reach at least
half the training-label handoff share, or training stops.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    INSTRUCTION, MARKER, RUNS, SEED_WARMUP_HOLDOUT, SMALL_MODEL, guard_gpu, read_jsonl,
)

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MAX_LEN = 1536


def build(tok, rows):
    out = []
    for r in rows:
        if not r.get("target"):
            continue
        msgs = [{"role": "user", "content": f"{r['question']}\n{INSTRUCTION}"}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(r["target"], add_special_tokens=False)["input_ids"]
        t_ids = t_ids + [tok.convert_tokens_to_ids("<|im_end|>")]
        ids = p_ids + t_ids
        if len(ids) > MAX_LEN:
            continue
        out.append({"input_ids": ids, "labels": [-100] * len(p_ids) + t_ids[:],
                    "label_class": r["label"], "question": r["question"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--upsample-handoff", type=int, default=1)
    ap.add_argument("--gate-ratio", type=float, default=0.5)
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    run_name = args.run_name

    guard_gpu()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainerCallback, TrainingArguments)

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    rows = read_jsonl(args.targets)
    ex = build(tok, rows)
    rng = np.random.default_rng(SEED_WARMUP_HOLDOUT)
    perm = rng.permutation(len(ex))
    nh = int(0.10 * len(ex))
    hold = [ex[i] for i in perm[:nh]]
    train = [ex[i] for i in perm[nh:]]
    if args.upsample_handoff > 1:
        extra = [e for e in train if e["label_class"].startswith("handoff")]
        train = train + extra * (args.upsample_handoff - 1)
        rng.shuffle(train)
        print(f"[TRAIN] upsampled handoff x{args.upsample_handoff}: "
              f"+{len(extra)*(args.upsample_handoff-1)}", flush=True)
    cls = {}
    for e in train:
        cls[e["label_class"]] = cls.get(e["label_class"], 0) + 1
    share = 100.0 * sum(v for k, v in cls.items() if k.startswith("handoff")) / len(train)
    print(f"[TRAIN] {run_name}: examples {len(ex)} train {len(train)} holdout {len(hold)}",
          flush=True)
    print(f"[TRAIN] class mix {cls}  handoff share {share:.2f}%", flush=True)

    class DS(torch.utils.data.Dataset):
        def __init__(self, d): self.d = d
        def __len__(self): return len(self.d)
        def __getitem__(self, i): return self.d[i]

    def collate(b):
        m = max(len(x["input_ids"]) for x in b)
        pad = tok.pad_token_id or tok.eos_token_id
        ids = torch.full((len(b), m), pad, dtype=torch.long)
        lab = torch.full((len(b), m), -100, dtype=torch.long)
        att = torch.zeros((len(b), m), dtype=torch.long)
        for i, x in enumerate(b):
            n = len(x["input_ids"])
            ids[i, :n] = torch.tensor(x["input_ids"])
            lab[i, :n] = torch.tensor(x["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    model = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS,
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.config.use_cache = False
    outdir = RUNS / run_name
    outdir.mkdir(parents=True, exist_ok=True)

    gate = {"label_handoff_share_pct": share, "gate_ratio": args.gate_ratio,
            "required_pct": args.gate_ratio * share}
    print(f"[GATE] after epoch 1 the holdout handoff rate must be >= "
          f"{gate['required_pct']:.2f}%", flush=True)

    def holdout_rate(mdl, examples, bs=16, max_new=400):
        mdl.eval()
        ck = getattr(mdl, "is_gradient_checkpointing", False)
        if ck:
            mdl.gradient_checkpointing_disable()
        mdl.config.use_cache = True
        tok.padding_side = "left"
        pad = tok.pad_token_id or tok.eos_token_id
        n_h = 0
        with torch.no_grad():
            for i in range(0, len(examples), bs):
                ch = examples[i:i + bs]
                pr = [tok.apply_chat_template(
                    [{"role": "user", "content": f"{e['question']}\n{INSTRUCTION}"}],
                    tokenize=False, add_generation_prompt=True) for e in ch]
                enc = tok(pr, return_tensors="pt", padding=True).to(mdl.device)
                o = mdl.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=pad)
                for g in o[:, enc["input_ids"].shape[1]:]:
                    if MARKER in tok.decode(g, skip_special_tokens=True):
                        n_h += 1
        tok.padding_side = "right"
        mdl.config.use_cache = False
        if ck:
            mdl.gradient_checkpointing_enable()
        mdl.train()
        return 100.0 * n_h / len(examples)

    class Gate(TrainerCallback):
        fired = False
        def on_epoch_end(self, a, state, control, **kw):
            if self.fired or state.epoch is None or state.epoch < 0.99:
                return control
            self.fired = True
            t0 = time.time()
            rate = holdout_rate(model, hold)
            gate.update({"holdout_handoff_rate_pct": rate,
                         "epoch1_seconds": time.time() - t0,
                         "passed": bool(rate >= gate["required_pct"])})
            print(f"[GATE] epoch 1: holdout handoff {rate:.2f}% vs required "
                  f">= {gate['required_pct']:.2f}% -> "
                  f"{'PASS' if gate['passed'] else 'FAIL'}", flush=True)
            json.dump(gate, open(outdir / "epoch1_gate.json", "w"), indent=2)
            if not gate["passed"]:
                control.should_training_stop = True
            return control

    targs = TrainingArguments(
        output_dir=str(outdir / "trainer"), num_train_epochs=args.epochs,
        learning_rate=args.lr, per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum, bf16=True,
        gradient_checkpointing=True, logging_steps=20, save_strategy="no",
        report_to="none", run_name=run_name, warmup_steps=12,
        lr_scheduler_type="cosine", eval_strategy="epoch",
        per_device_eval_batch_size=args.batch)
    torch.cuda.reset_peak_memory_stats()
    tr = Trainer(model=model, args=targs, train_dataset=DS(train),
                 eval_dataset=DS(hold), data_collator=collate, callbacks=[Gate()])
    tr.train()
    peak = torch.cuda.max_memory_reserved() / 2**30
    model.save_pretrained(str(outdir / "adapter"))
    json.dump({"targets": str(args.targets), "n_train": len(train), "n_holdout": len(hold),
               "class_mix": cls, "label_handoff_share_pct": share,
               "upsample_handoff": args.upsample_handoff, "gate": gate,
               "epochs": args.epochs, "lr": args.lr, "peak_reserved_gib": peak,
               "log_history": tr.state.log_history},
              open(outdir / "train_summary.json", "w"), indent=2)
    print(f"[DONE] {run_name}: adapter -> {outdir/'adapter'}  peak {peak:.2f} GiB")
    print(f"[ALERT] {run_name} finished | peak {peak:.2f} GiB")


if __name__ == "__main__":
    main()
