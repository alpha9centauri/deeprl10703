"""E2: supervised warm-up. LoRA on Qwen2.5-1.5B-Instruct over the E1 targets.

The prompt carries the NORMAL system message and says nothing about handing off.
The behaviour has to come from the targets, not from an instruction -- that is the
whole point, given that prompting alone produced one handoff in 7,973 questions.

Loss is on assistant tokens only: the prompt portion is masked to -100.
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


def build_examples(tok, rows):
    """Return (input_ids, labels) with the prompt masked out."""
    out = []
    for r in rows:
        if r["label"] == "dropped" or r.get("target") is None:
            continue
        msgs = [{"role": "user", "content": f"{r['question']}\n{INSTRUCTION}"}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        # the assistant turn: the target text, then the turn-end token
        t_ids = tok(r["target"], add_special_tokens=False)["input_ids"]
        t_ids = t_ids + [tok.convert_tokens_to_ids("<|im_end|>")]
        ids = p_ids + t_ids
        if len(ids) > MAX_LEN:
            continue
        labels = [-100] * len(p_ids) + t_ids[:]       # assistant tokens only
        out.append({"input_ids": ids, "labels": labels, "label_class": r["label"],
                    "question": r["question"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--run-name", default="e2-warmup")
    ap.add_argument("--upsample-handoff", type=int, default=1,
                    help="repeat every handoff example this many times in training")
    ap.add_argument("--gate-ratio", type=float, default=0.5,
                    help="after epoch 1 the holdout handoff rate must be at least "
                         "this fraction of the training-label handoff share")
    args = ap.parse_args()

    guard_gpu()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainingArguments)

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    rows = []
    for ds in ("gsm8k", "math"):
        rows += read_jsonl(RUNS / f"e1_warmup_{ds}.jsonl")
    ex = build_examples(tok, rows)
    rng = np.random.default_rng(SEED_WARMUP_HOLDOUT)
    perm = rng.permutation(len(ex))
    n_hold = int(0.10 * len(ex))
    hold = [ex[i] for i in perm[:n_hold]]
    train = [ex[i] for i in perm[n_hold:]]
    if args.upsample_handoff > 1:
        extra = [e for e in train if e["label_class"] != "no_handoff"]
        train = train + extra * (args.upsample_handoff - 1)
        rng.shuffle(train)
        print(f"[E2] upsampled handoff examples x{args.upsample_handoff}: "
              f"+{len(extra)*(args.upsample_handoff-1)} rows", flush=True)
    cls = {}
    for e in train:
        cls[e["label_class"]] = cls.get(e["label_class"], 0) + 1
    print(f"[E2] examples {len(ex)}  train {len(train)}  holdout {len(hold)} "
          f"(seed {SEED_WARMUP_HOLDOUT})", flush=True)
    print(f"[E2] train class mix: {cls}", flush=True)

    class DS(torch.utils.data.Dataset):
        def __init__(self, d): self.d = d
        def __len__(self): return len(self.d)
        def __getitem__(self, i): return self.d[i]

    def collate(batch):
        # input_ids/labels only; question and label_class are carried for the gate
        m = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id or tok.eos_token_id
        ids = torch.full((len(batch), m), pad, dtype=torch.long)
        lab = torch.full((len(batch), m), -100, dtype=torch.long)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    model = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS,
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.config.use_cache = False

    outdir = RUNS / args.run_name
    targs = TrainingArguments(
        output_dir=str(outdir / "trainer"), num_train_epochs=args.epochs,
        learning_rate=args.lr, per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum, bf16=True,
        gradient_checkpointing=True, logging_steps=10, save_strategy="no",
        report_to="wandb", run_name=args.run_name, warmup_steps=12,
        lr_scheduler_type="cosine", eval_strategy="epoch",
        per_device_eval_batch_size=args.batch,
    )
    label_handoff_share = 100.0 * sum(
        1 for e in train if e["label_class"] != "no_handoff") / len(train)
    gate = {"label_handoff_share_pct": label_handoff_share,
            "gate_ratio": args.gate_ratio,
            "required_pct": args.gate_ratio * label_handoff_share}
    print(f"[GATE] training-label handoff share {label_handoff_share:.2f}%; "
          f"after epoch 1 the holdout rate must be >= "
          f"{gate['required_pct']:.2f}%", flush=True)

    from transformers import TrainerCallback

    def holdout_handoff_rate(mdl, examples, bs=16, max_new=400):
        """Greedy-generate on the holdout and count outputs containing the marker."""
        mdl.eval()
        was_ckpt = getattr(mdl, "is_gradient_checkpointing", False)
        if was_ckpt:
            mdl.gradient_checkpointing_disable()
        mdl.config.use_cache = True
        tok.padding_side = "left"
        pad = tok.pad_token_id or tok.eos_token_id
        n_h = 0
        with torch.no_grad():
            for i in range(0, len(examples), bs):
                chunk = examples[i:i + bs]
                prompts = [tok.apply_chat_template(
                    [{"role": "user", "content": f"{e['question']}\n{INSTRUCTION}"}],
                    tokenize=False, add_generation_prompt=True) for e in chunk]
                enc = tok(prompts, return_tensors="pt", padding=True).to(mdl.device)
                out = mdl.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                   temperature=None, top_p=None, top_k=None,
                                   pad_token_id=pad)
                gen = out[:, enc["input_ids"].shape[1]:]
                for g in gen:
                    if MARKER in tok.decode(g, skip_special_tokens=True):
                        n_h += 1
        tok.padding_side = "right"
        mdl.config.use_cache = False
        if was_ckpt:
            mdl.gradient_checkpointing_enable()
        mdl.train()
        return 100.0 * n_h / len(examples)

    class Epoch1Gate(TrainerCallback):
        fired = False
        def on_epoch_end(self, a, state, control, **kw):
            if self.fired or state.epoch is None or state.epoch < 0.99:
                return control
            self.fired = True
            t0 = time.time()
            rate = holdout_handoff_rate(model, hold)
            gate["holdout_handoff_rate_pct"] = rate
            gate["epoch1_seconds"] = time.time() - t0
            ok = rate >= gate["required_pct"]
            gate["passed"] = bool(ok)
            print(f"[GATE] epoch 1: holdout handoff rate {rate:.2f}% vs required "
                  f">= {gate['required_pct']:.2f}%  -> {'PASS' if ok else 'FAIL'}",
                  flush=True)
            json.dump(gate, open(outdir / "epoch1_gate.json", "w"), indent=2)
            if not ok:
                print("[GATE] stopping: holdout handoff rate is under half the "
                      "training-label share", flush=True)
                control.should_training_stop = True
            return control

    torch.cuda.reset_peak_memory_stats()
    outdir.mkdir(parents=True, exist_ok=True)
    tr = Trainer(model=model, args=targs, train_dataset=DS(train),
                 eval_dataset=DS(hold), data_collator=collate,
                 callbacks=[Epoch1Gate()])
    tr.train()
    peak = torch.cuda.max_memory_reserved() / 2**30
    model.save_pretrained(str(outdir / "adapter"))
    json.dump({"n_examples": len(ex), "n_train": len(train), "n_holdout": len(hold),
               "class_mix": cls, "epochs": args.epochs, "lr": args.lr,
               "batch": args.batch, "accum": args.accum,
               "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": TARGETS},
               "max_len": MAX_LEN, "peak_reserved_gib": peak,
               "upsample_handoff": args.upsample_handoff, "gate": gate,
               "log_history": tr.state.log_history},
              open(outdir / "train_summary.json", "w"), indent=2)
    print(f"[DONE] adapter -> {outdir/'adapter'}  peak {peak:.2f} GiB")
    print(f"[ALERT] {args.run_name} finished | {len(train)} examples, peak {peak:.2f} GiB")


if __name__ == "__main__":
    main()
