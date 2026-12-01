"""E3: GRPO pilot with forced exploration, starting from the E2 warm-up adapter.

TRL 1.14.2 takes a custom rollout_func returning prompt_ids / completion_ids /
logprobs plus extra fields, and an env_mask that it uses directly as the loss
mask (1 = model token, 0 = environment token). The 7B's continuation therefore
enters the sequence and takes no gradient, without writing a GRPO loop by hand.

Rollout per prompt:
  1. the small model generates, stopping at "<HANDOFF>"
  2. with probability epsilon the rollout is instead cut at a uniformly random
     line break and "<HANDOFF>" appended -- forced exploration, so the policy
     sees the action's value before it ever chooses it
  3. if it handed off, the frozen 7B continues from the prefix
  4. reward R = 1[correct] - lambda * cost / C_big

Epsilon falls linearly 0.2 -> 0 by step 100.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    BIG_MODEL, C_BIG_BIG, C_BIG_SMALL, INSTRUCTION, MARKER, RUNS, SEED_GRPO_PROMPTS,
    SERVER_URL, SMALL_MODEL, guard_gpu, load_split, read_jsonl, score_answer,
)

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EPS_START, EPS_END_STEP = 0.2, 100
SERVER_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 512, "logprobs": 0}
STATS = {"steps": []}


def server_continue(prompts, batch=32):
    out = []
    for s in range(0, len(prompts), batch):
        r = requests.post(f"{SERVER_URL}/v1/completions", timeout=1800,
                          json={"model": "big", "prompt": prompts[s:s + batch],
                                **SERVER_SAMPLING})
        r.raise_for_status()
        for c in sorted(r.json()["choices"], key=lambda c: c["index"]):
            lp = c.get("logprobs") or {}
            out.append({"text": c["text"], "tokens": len(lp.get("tokens") or [])})
    return out


def make_rollout(cfg):
    """Build the rollout_func closure. cfg carries lambda, C_big, tokenizers."""
    btok = cfg["btok"]
    logged = {"first": False, "example": False}

    def rollout(prompts, trainer):
        from vllm import SamplingParams
        step = int(trainer.state.global_step)
        eps = max(0.0, EPS_START * (1.0 - step / EPS_END_STEP))
        # TRL's RepeatSampler already repeats each unique prompt num_generations
        # times before calling the rollout, so `prompts` IS the full generation
        # batch and exactly one completion per row is expected. Asking vLLM for
        # n=num_generations here produced num_generations x too many completions
        # and an index-out-of-bounds inside the trainer.
        rng = random.Random(SEED_GRPO_PROMPTS + step)

        # --- 1. small-model generation through TRL's own vLLM engine ---
        sp = SamplingParams(
            n=1, temperature=cfg["temperature"], top_p=1.0,
            max_tokens=cfg["max_completion_length"],
            stop=[MARKER], include_stop_str_in_output=False)
        if not logged["first"]:
            print(f"[SAMPLING/rollout] first request: temperature={sp.temperature} "
                  f"top_p={sp.top_p} top_k={sp.top_k} "
                  f"repetition_penalty={sp.repetition_penalty} "
                  f"max_tokens={sp.max_tokens} stop={sp.stop} n={sp.n}", flush=True)
            logged["first"] = True

        def user_content(p):
            return p[0]["content"] if isinstance(p, list) else p

        questions = [user_content(p).split("\n" + INSTRUCTION)[0] for p in prompts]
        golds = [cfg["gold_by_q"][q] for q in questions]

        texts = [trainer.processing_class.apply_chat_template(
            p if isinstance(p, list) else [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True) for p in prompts]
        llm = trainer.vllm_generation.llm
        outs = llm.generate(texts, sp, use_tqdm=False)

        prompt_ids, completion_ids, logprobs, env_mask = [], [], [], []
        rewards, meta = [], []
        pend_idx, pend_prompt = [], []
        rows = []
        for pi, o in enumerate(outs):
            p_ids = list(o.prompt_token_ids)
            for c in o.outputs:
                txt = c.text
                ids = list(c.token_ids)
                lps = [l[t].logprob for l, t in zip(c.logprobs, ids)] if c.logprobs \
                      else [0.0] * len(ids)
                did = (c.finish_reason == "stop" and c.stop_reason == MARKER)
                forced = False
                if not did and eps > 0 and rng.random() < eps:
                    # force a handoff at a uniformly random line break
                    brk = [k for k, ch in enumerate(txt) if ch == "\n"]
                    if brk:
                        cutc = rng.choice(brk) + 1
                        txt = txt[:cutc]
                        ids = trainer.processing_class(
                            txt, add_special_tokens=False)["input_ids"]
                        lps = lps[:len(ids)] + [0.0] * max(0, len(ids) - len(lps))
                        lps = lps[:len(ids)]
                        did, forced = True, True
                rows.append({"pi": pi, "p_ids": p_ids, "ids": ids, "lps": lps,
                             "text": txt, "handoff": did, "forced": forced})
        # --- 2. the frozen 7B continues every handoff ---
        hidx = [i for i, r in enumerate(rows) if r["handoff"]]
        if hidx:
            cps = [cfg["chat_prefix"](btok, questions[rows[i]["pi"]])
                   + rows[i]["text"] for i in hidx]
            conts = server_continue(cps)
        else:
            conts = []
        cmap = dict(zip(hidx, conts))

        marker_ids = trainer.processing_class(MARKER, add_special_tokens=False)["input_ids"]
        for i, r in enumerate(rows):
            gold = golds[r["pi"]]
            ids, lps = list(r["ids"]), list(r["lps"])
            mask = [1] * len(ids)
            if r["handoff"]:
                c = cmap[i]
                answer = r["text"] + c["text"]
                big_tok = c["tokens"]
                # the marker and the 7B's text are environment: no gradient
                env_ids = marker_ids + trainer.processing_class(
                    c["text"], add_special_tokens=False)["input_ids"]
                ids += env_ids
                lps += [0.0] * len(env_ids)
                mask += [0] * len(env_ids)
            else:
                answer, big_tok = r["text"], 0
            ok, _ = score_answer(gold, answer)
            cost = len(r["ids"]) * C_BIG_SMALL + big_tok * C_BIG_BIG
            R = float(ok) - cfg["lam"] * cost / cfg["c_big"]
            prompt_ids.append(r["p_ids"]); completion_ids.append(ids)
            logprobs.append(lps); env_mask.append(mask)
            rewards.append(R)
            meta.append({"handoff": r["handoff"], "forced": r["forced"],
                         "correct": ok, "cost": cost})

            if not logged["example"] and r["handoff"] and r["text"].strip():
                logged["example"] = True
                ex = {"step": step, "question": questions[r["pi"]][:400],
                      "small_text": r["text"], "marker": MARKER,
                      "big_continuation": cmap[i]["text"][:800],
                      "correct": ok, "small_tokens": len(r["ids"]),
                      "big_tokens": big_tok, "cost": cost, "reward": R,
                      "forced": r["forced"]}
                (RUNS / cfg["run_name"]).mkdir(parents=True, exist_ok=True)
                json.dump(ex, open(RUNS / cfg["run_name"] / "example_rollout.json",
                                   "w"), indent=2)
                print(f"[EXAMPLE] wrote one full handoff rollout to "
                      f"runs/main1/{cfg['run_name']}/example_rollout.json", flush=True)

        nf = sum(m["forced"] for m in meta)
        nh = sum(m["handoff"] for m in meta)
        st = {"step": step, "eps": eps, "n": len(meta), "handoffs": nh,
              "forced": nf, "mean_reward": float(np.mean(rewards)),
              "mean_cost": float(np.mean([m["cost"] for m in meta])),
              "acc": float(np.mean([m["correct"] for m in meta]))}
        STATS["steps"].append(st)
        print(f"[ROLLOUT] step={step} eps={eps:.3f} handoff={nh}/{len(meta)} "
              f"forced={nf} reward={st['mean_reward']:.4f} acc={st['acc']:.3f} "
              f"cost={st['mean_cost']:.0f}", flush=True)
        (RUNS / cfg["run_name"]).mkdir(parents=True, exist_ok=True)
        json.dump(STATS, open(RUNS / cfg["run_name"] / "rollout_stats.json", "w"),
                  indent=2)

        assert len(completion_ids) == len(prompts), (
            f"rollout must return one completion per prompt: "
            f"{len(completion_ids)} vs {len(prompts)}")
        return {"prompt_ids": prompt_ids, "completion_ids": completion_ids,
                "logprobs": logprobs, "env_mask": env_mask,
                "precomputed_reward": rewards}

    return rollout


def main():
    global EPS_START
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="E2 warm-up adapter to start from")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--c-big", type=float, required=True)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--eps-start", type=float, default=0.2)
    ap.add_argument("--no-vllm", action="store_true")
    ap.add_argument("--run-name", default="e3-grpo")
    ap.add_argument("--ckpt-every", type=int, default=50)
    args = ap.parse_args()
    EPS_START = args.eps_start

    guard_gpu()
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from main1_common import chat_prefix

    (RUNS / "e3").mkdir(parents=True, exist_ok=True)
    stok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    btok = AutoTokenizer.from_pretrained(BIG_MODEL)

    # GRPO prompts come from TRAIN minus the warm-up subset, so the policy is not
    # re-fit on the questions whose targets it already imitated
    used = set()
    for ds in ("gsm8k", "math"):
        f = RUNS / f"e1_warmup_{ds}.jsonl"
        if f.exists():
            used |= {r["id"] for r in read_jsonl(f)}
    pool = []
    for ds in ("gsm8k", "math"):
        pool += [r for r in load_split(ds, "train") if r["id"] not in used]
    rng = np.random.default_rng(SEED_GRPO_PROMPTS)
    rng.shuffle(pool)
    print(f"[SETUP] GRPO prompt pool {len(pool)} "
          f"(TRAIN minus {len(used)} warm-up ids)", flush=True)

    gold_by_q = {r["question"]: r["gold"] for r in pool}
    ds_rows = [{"prompt": [{"role": "user",
                            "content": f"{r['question']}\n{INSTRUCTION}"}]} for r in pool]
    train_ds = Dataset.from_list(ds_rows)

    cfg = {"btok": btok, "lam": args.lam, "c_big": args.c_big,
           "temperature": args.temperature,
           "max_completion_length": args.max_completion_length,
           "chat_prefix": chat_prefix, "gold_by_q": gold_by_q,
           "run_name": args.run_name}
    rollout = make_rollout(cfg)

    def reward_precomputed(completions, precomputed_reward=None, **kw):
        return list(precomputed_reward)

    gen_batch = args.prompts_per_step * args.num_generations
    gcfg = GRPOConfig(
        output_dir=str(RUNS / args.run_name / "trainer"),
        run_name=args.run_name, learning_rate=args.lr, beta=args.beta,
        temperature=args.temperature, num_generations=args.num_generations,
        generation_batch_size=gen_batch,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=gen_batch // args.micro_batch,
        max_completion_length=args.max_completion_length,
        max_steps=args.steps, logging_steps=1, save_strategy="no",
        bf16=True, gradient_checkpointing=True, report_to="wandb",
        log_completions=False,
        use_vllm=not args.no_vllm,
        **({"vllm_mode": "colocate"} if not args.no_vllm else {}),
    )
    os.environ.setdefault("WANDB_PROJECT", "handoff-rl")
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "0")

    base = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    print(f"[SETUP] started from warm-up adapter {args.adapter}", flush=True)

    from transformers import TrainerCallback

    class Checkpoint(TrainerCallback):
        """Save the adapter every --ckpt-every steps.

        Evaluating mid-training would mean standing up a second vLLM engine on the
        same card the trainer is using; saving and evaluating afterwards keeps one
        GPU job at a time and costs nothing but disk.
        """
        def on_step_end(self, a, state, control, **kw):
            st = int(state.global_step)
            if st > 0 and st % args.ckpt_every == 0:
                d = RUNS / args.run_name / f"ckpt-{st}"
                trainer.model.save_pretrained(str(d))
                print(f"[CKPT] step {st} -> {d}", flush=True)
            return control

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer = GRPOTrainer(model=model, reward_funcs=reward_precomputed, args=gcfg,
                          train_dataset=train_ds, rollout_func=rollout,
                          callbacks=[Checkpoint()])
    trainer.train()
    wall = time.time() - t0
    peak = torch.cuda.max_memory_reserved() / 2**30
    out = RUNS / args.run_name
    trainer.model.save_pretrained(str(out / "adapter"))
    json.dump({"steps": args.steps, "wall_seconds": wall,
               "seconds_per_step": wall / max(args.steps, 1),
               "peak_reserved_gib": peak, "lam": args.lam, "c_big": args.c_big,
               "eps_start": EPS_START, "eps_end_step": EPS_END_STEP,
               "prompts_per_step": args.prompts_per_step,
               "num_generations": args.num_generations,
               "use_vllm": not args.no_vllm,
               "log_history": trainer.state.log_history},
              open(out / "train_summary.json", "w"), indent=2)
    print(f"[DONE] {args.run_name}: {args.steps} steps, {wall/60:.1f} min "
          f"({wall/max(args.steps,1):.1f} s/step), peak {peak:.2f} GiB")
    print(f"[ALERT] {args.run_name} finished | {args.steps} steps, "
          f"{wall/max(args.steps,1):.1f} s/step")


if __name__ == "__main__":
    main()
