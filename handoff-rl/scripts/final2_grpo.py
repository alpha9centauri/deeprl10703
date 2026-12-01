"""GRPO in restart mode with precomputed 7B answers. No live 7B server.

In restart mode the 7B solves the bare question, so its answer is independent of
the policy and can be looked up. That removes the server from the loop, which is
what lets two lambdas train at once, one per GPU.

Rollout per prompt row (TRL repeats each prompt num_generations times before
calling this, so exactly one completion per row is returned):
  1. the small model generates, stopping at "<HANDOFF>"
  2. with probability epsilon the rollout is instead cut at a random line break
     and the marker appended -- forced exploration
  3. handoff -> the precomputed 7B answer; no handoff -> score its own text
  4. R = 1[correct] - lambda * cost / C_big
The marker and nothing else enters the completion for a handoff; there are no
environment tokens to mask, because the 7B's text is never fed back to the policy.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import (
    C_BIG_BIG, C_BIG_SMALL, INSTRUCTION, MARKER, RUNS, SMALL_MODEL, guard_gpu,
    read_jsonl, score_answer,
)

EPS_END_STEP = 100
STATS = {"steps": []}
# TRL's value for a token vLLM never scored: it zeroes the token's importance
# correction, where a made-up 0.0 would claim the token had probability 1
UNSCORED = float("nan")


def make_rollout(cfg):
    logged = {"first": False, "example": False}

    def rollout(prompts, trainer):
        from vllm import SamplingParams
        step = int(trainer.state.global_step)
        eps = max(0.0, cfg["eps_start"] * (1.0 - step / EPS_END_STEP))
        rng = random.Random(cfg["seed"] + step)

        def user_content(p):
            return p[0]["content"] if isinstance(p, list) else p
        questions = [user_content(p).split("\n" + INSTRUCTION)[0] for p in prompts]

        # logprobs=0 returns the sampled token's own logprob. TRL multiplies each
        # completion's loss by exp(sum(policy - sampling logprob)), so without them
        # every weight collapses to the completion's own probability
        sp = SamplingParams(n=1, temperature=cfg["temperature"], top_p=1.0,
                            max_tokens=cfg["max_completion_length"],
                            stop=[MARKER], include_stop_str_in_output=False,
                            logprobs=0)
        if not logged["first"]:
            print(f"[SAMPLING/rollout] first request: temperature={sp.temperature} "
                  f"top_p={sp.top_p} top_k={sp.top_k} "
                  f"repetition_penalty={sp.repetition_penalty} "
                  f"max_tokens={sp.max_tokens} stop={sp.stop} n={sp.n} "
                  f"logprobs={sp.logprobs}", flush=True)
            logged["first"] = True

        texts = [trainer.processing_class.apply_chat_template(
            p if isinstance(p, list) else [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True) for p in prompts]
        outs = trainer.vllm_generation.llm.generate(texts, sp, use_tqdm=False)

        marker_ids = trainer.processing_class(MARKER, add_special_tokens=False)["input_ids"]
        prompt_ids, completion_ids, logprobs = [], [], []
        rewards, meta = [], []
        for pi, o in enumerate(outs):
            c = o.outputs[0]
            q = questions[pi]
            rec = cfg["by_q"].get(q)
            ids = list(c.token_ids)
            lps = [l[t].logprob for l, t in zip(c.logprobs, ids)]
            text = c.text
            did = (c.finish_reason == "stop" and c.stop_reason == MARKER)
            forced = False
            if not did and eps > 0 and rng.random() < eps:
                brk = [k for k, ch in enumerate(text) if ch == "\n"]
                if brk:
                    cut = rng.choice(brk) + 1
                    text = text[:cut]
                    sampled = ids
                    ids = trainer.processing_class(
                        text, add_special_tokens=False)["input_ids"]
                    # retokenizing the cut text can disagree with what vLLM sampled
                    # near the cut, and past the first disagreement nothing was scored
                    same = next((k for k, (a, b) in enumerate(zip(ids, sampled)) if a != b),
                                min(len(ids), len(sampled)))
                    lps = lps[:same] + [UNSCORED] * (len(ids) - same)
                    did, forced = True, True
            if did:
                # the marker is the policy's own action: it stays in the completion
                ids = ids + marker_ids
                lps = lps + [UNSCORED] * len(marker_ids)
                ok = bool(rec["big_correct"])
                big_tok = rec["big_tokens"]
            else:
                ok, _ = score_answer(rec["gold"], text)
                big_tok = 0
            small_tok = len(ids) - (len(marker_ids) if did else 0)
            cost = small_tok * C_BIG_SMALL + big_tok * C_BIG_BIG
            R = float(ok) - cfg["lam"] * cost / cfg["c_big"]
            prompt_ids.append(list(o.prompt_token_ids))
            completion_ids.append(ids)
            logprobs.append(lps)
            rewards.append(R)
            meta.append({"handoff": did, "forced": forced, "correct": ok,
                         "cost": cost, "rescuable": None})

            if not logged["example"] and did and not forced:
                logged["example"] = True
                (RUNS / cfg["run_name"]).mkdir(parents=True, exist_ok=True)
                json.dump({"step": step, "question": q[:500], "small_text": text, "small_text_is_empty": not text.strip(),
                           "marker": MARKER, "big_answer_lookup": rec["big_text"][:900],
                           "big_correct": ok, "small_tokens": small_tok,
                           "big_tokens": big_tok, "cost": cost, "reward": R,
                           "forced": False,
                           # vLLM keeps a stop string's tokens in token_ids on some
                           # builds; if so, appending marker_ids writes it twice
                           "vllm_ids_end_with_marker":
                               list(c.token_ids[-len(marker_ids):]) == marker_ids},
                          open(RUNS / cfg["run_name"] / "example_rollout.json", "w"),
                          indent=2)
                print("[EXAMPLE] wrote a model-chosen handoff rollout", flush=True)

        assert len(completion_ids) == len(prompts), \
            f"{len(completion_ids)} completions vs {len(prompts)} prompts"
        nh = sum(m["handoff"] for m in meta)
        nf = sum(m["forced"] for m in meta)
        # Does the handoff DECISION vary inside a prompt group? GRPO's advantage
        # is computed within the group, so a group whose eight samples all make
        # the same choice gives the decision no gradient at all -- the rewards
        # can still differ (through correctness) and produce a non-zero
        # reward_std, which is why frac_reward_zero_std does not answer this.
        # RepeatSampler repeats each prompt contiguously; the assert catches it
        # if that ever stops being true.
        g = trainer.num_generations
        groups = [meta[i:i + g] for i in range(0, len(meta), g)]
        assert all(len({questions[i + j] for j in range(len(gr))}) == 1
                   for i, gr in zip(range(0, len(meta), g), groups)), \
            "prompt group is not contiguous; group-mix stats would be wrong"
        mixed = sum(0 < sum(m["handoff"] for m in gr) < len(gr) for gr in groups)
        mixed_chosen = sum(
            0 < sum(m["handoff"] and not m["forced"] for m in gr) < len(gr)
            for gr in groups)
        st = {"step": step, "eps": eps, "n": len(meta), "handoffs": nh, "forced": nf,
              "n_groups": len(groups), "mixed_groups": mixed,
              "mixed_groups_chosen_only": mixed_chosen,
              "chosen": nh - nf, "mean_reward": float(np.mean(rewards)),
              "acc": float(np.mean([m["correct"] for m in meta])),
              "mean_cost": float(np.mean([m["cost"] for m in meta])),
              # rescue share is deliberately absent here: it needs the small
              # model's correctness per question, which exists only for warm-up
              # questions, and the pool is disjoint from those. The DEV
              # checkpoints report it where eval_base_* makes it well defined.
              }
        STATS["steps"].append(st)
        print(f"[ROLLOUT] step={step} eps={eps:.3f} handoff={nh}/{len(meta)} "
              f"(chosen {nh-nf}, forced {nf}) reward={st['mean_reward']:.4f} "
              f"acc={st['acc']:.3f} cost={st['mean_cost']:.0f} "
              f"mixed={mixed}/{len(groups)}", flush=True)
        json.dump(STATS, open(RUNS / cfg["run_name"] / "rollout_stats.json", "w"),
                  indent=2)
        return {"prompt_ids": prompt_ids, "completion_ids": completion_ids,
                "logprobs": logprobs, "precomputed_reward": rewards}

    return rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--c-big", type=float, required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--eps-start", type=float, default=0.1)
    ap.add_argument("--math-frac", type=float, default=0.75)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=50204)
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()

    guard_gpu()
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out = RUNS / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    pool = read_jsonl(RUNS / "final2_pool.jsonl")
    big = {r["id"]: r for r in read_jsonl(RUNS / "final2_pool_big.jsonl")}
    small = {}
    for ds in ("gsm8k", "math"):
        for r in read_jsonl(RUNS / f"e1a_small_{ds}.jsonl"):
            small[r["id"]] = r
    by_q = {}
    for r in pool:
        b = big[r["id"]]
        by_q[r["question"]] = {
            "gold": r["gold"], "big_correct": b["big_correct"],
            "big_tokens": b["big_tokens"], "big_text": b["big_text"],
            "level": r.get("level"), "dataset": r["pool_dataset"],
            # "rescuable" needs the small model's own correctness, which exists only
            # for warm-up-subset questions; the pool is disjoint from those, so this
            # is logged as unknown-but-False rather than silently wrong
            "small_wrong_big_right": False}

    # 75/25 MATH/GSM8K sampling over a pool that is 50/50 by availability
    m = [r for r in pool if r["pool_dataset"] == "math"]
    g = [r for r in pool if r["pool_dataset"] == "gsm8k"]
    rng = np.random.default_rng(args.seed)
    n_draw = args.steps * args.prompts_per_step
    n_m = int(round(args.math_frac * n_draw))
    draw = ([m[i] for i in rng.integers(0, len(m), n_m)]
            + [g[i] for i in rng.integers(0, len(g), n_draw - n_m)])
    rng.shuffle(draw)
    print(f"[SETUP] pool {len(pool)} ({len(m)} MATH / {len(g)} GSM8K); "
          f"drawing {n_draw} prompts at {args.math_frac:.0%} MATH", flush=True)

    ds_rows = [{"prompt": [{"role": "user",
                            "content": f"{r['question']}\n{INSTRUCTION}"}]}
               for r in draw]
    train_ds = Dataset.from_list(ds_rows)

    cfg = {"lam": args.lam, "c_big": args.c_big, "temperature": args.temperature,
           "max_completion_length": args.max_completion_length, "by_q": by_q,
           "eps_start": args.eps_start, "seed": args.seed,
           "run_name": args.run_name}
    rollout = make_rollout(cfg)

    def reward_precomputed(completions, precomputed_reward=None, **kw):
        return list(precomputed_reward)

    gen_batch = args.prompts_per_step * args.num_generations
    gcfg = GRPOConfig(
        output_dir=str(out / "trainer"), run_name=args.run_name,
        learning_rate=args.lr, beta=args.beta, temperature=args.temperature,
        num_generations=args.num_generations, generation_batch_size=gen_batch,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=gen_batch // args.micro_batch,
        max_completion_length=args.max_completion_length, max_steps=args.steps,
        logging_steps=1, save_strategy="no", bf16=True,
        gradient_checkpointing=True, report_to="wandb", log_completions=False,
        use_vllm=True, vllm_mode="colocate")
    os.environ.setdefault("WANDB_PROJECT", "handoff-rl")

    base = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    print(f"[SETUP] starting from {args.adapter}  lambda={args.lam} "
          f"C_big={args.c_big:.1f}", flush=True)

    class Ckpt(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):
            s = int(state.global_step)
            if s > 0 and s % args.ckpt_every == 0:
                d = out / f"ckpt-{s}"
                trainer.model.save_pretrained(str(d))
                print(f"[CKPT] step {s} -> {d}", flush=True)
            return control

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer = GRPOTrainer(model=model, reward_funcs=reward_precomputed, args=gcfg,
                          train_dataset=train_ds, rollout_func=rollout,
                          callbacks=[Ckpt()])
    trainer.train()
    wall = time.time() - t0
    peak = torch.cuda.max_memory_reserved() / 2**30
    trainer.model.save_pretrained(str(out / "adapter"))
    json.dump({"lam": args.lam, "c_big": args.c_big, "steps": args.steps,
               "wall_seconds": wall, "seconds_per_step": wall / max(args.steps, 1),
               "peak_reserved_gib": peak, "eps_start": args.eps_start,
               "prompts_per_step": args.prompts_per_step,
               "num_generations": args.num_generations,
               "math_frac": args.math_frac, "seed": args.seed},
              open(out / "train_summary.json", "w"), indent=2)
    print(f"[DONE] {args.run_name}: {args.steps} steps, {wall/60:.1f} min "
          f"({wall/max(args.steps,1):.1f} s/step), peak {peak:.2f} GiB")
    print(f"[ALERT] {args.run_name} finished | {wall/max(args.steps,1):.1f} s/step")


if __name__ == "__main__":
    main()
