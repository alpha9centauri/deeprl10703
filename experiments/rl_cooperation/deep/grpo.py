"""Vendored from handoff-rl/scripts/final3_grpo.py at fix-rollout-logprobs (0a802be), the
importance-sampling-fixed rollout, for the experiments in prereg/PREREG_DEEP.md. Changes,
all in main() and the rollout's bookkeeping: the prompt pool comes from E1's cache
(--pool, MATH only); --mode solver_only removes the handoff action for E5; --dual-target
updates lambda by dual ascent for E6a; metrics go to log_history.json instead of W&B.
The rollout's generation, logprobs and reward are unchanged.

Original docstring follows.

final3: can GRPO move the handoff rate at all?

Same restart-mode setup as final2 at lambda=1.0, but with a 10x learning rate and
no forced exploration, to separate "the reward carries no usable signal" from
"the update was too small to move the policy".

Adds a per-step KL to the STARTING policy. final2 loaded one adapter, so TRL's
reference was the base model with adapters disabled -- its logged `kl` is
KL-to-base, not KL to R-immediate. Run B sets beta=0, where TRL logs no KL at
all, which is the main reason this is computed explicitly.

The starting policy is held as a CPU snapshot of the LoRA tensors ("swap" mode)
and written into the single registered adapter for the scoring forward, then
restored, so nothing that syncs weights to vLLM ever sees anything but the
current policy. "adapter" mode registers R-immediate a second time as a frozen
adapter instead. The two were compared at matched settings (steps=4, same seed)
and produce bit-identical rollouts -- 25/64 chosen handoffs, reward -0.0117,
cost 1235 -- so the second adapter does NOT disturb the sampled policy; swap is
the default only because it keeps exactly one adapter registered. Either way
step 0 must report kl_to_start == 0, which is the check that the estimator is
wired to the right weights.

Note when comparing runs: the prompt draw is n_draw = steps * prompts_per_step
from one seeded generator, so runs with different --steps see different
questions from step 0 onward and their early rollouts are NOT comparable.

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
KL_MICRO = 4          # sequences per forward; 64 at once does not fit beside vLLM
START_W = {}          # CPU snapshot of the starting policy's LoRA tensors
# TRL's value for a token vLLM never scored: it zeroes the token's importance
# correction, where a made-up 0.0 would claim the token had probability 1
UNSCORED = float("nan")


def _token_logprobs(model, ids_batch, pad_id, n_prompt):
    """Mean-per-token logprobs of the completion tokens under `model`."""
    import torch.nn.functional as F
    dev = next(model.parameters()).device
    L = max(len(x) for x in ids_batch)
    inp = torch.full((len(ids_batch), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(ids_batch), L), dtype=torch.long)
    for i, x in enumerate(ids_batch):
        inp[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
    inp, att = inp.to(dev), att.to(dev)
    logits = model(input_ids=inp, attention_mask=att).logits[:, :-1].float()
    tgt = inp[:, 1:]
    lp = torch.gather(F.log_softmax(logits, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)
    out = []
    for i, np_ in enumerate(n_prompt):
        # completion tokens only: positions np_-1 .. len-2 predict tokens np_ .. len-1
        end = len(ids_batch[i]) - 1
        out.append(lp[i, np_ - 1:end])
    return out


def snapshot_start(model):
    """Keep the starting LoRA tensors on CPU so they can be swapped in later."""
    START_W.clear()
    for n, p in model.named_parameters():
        if "lora_" in n:
            START_W[n] = p.detach().to("cpu", copy=True)
    print(f"[SETUP] snapshotted {len(START_W)} LoRA tensors as the start policy",
          flush=True)


def kl_to_start(trainer, prompt_ids, completion_ids):
    """KL(current || start) over the sampled completion tokens.

    Returns both estimators. k1 = mean(log pi_cur - log pi_start) is unbiased but
    can go negative on a finite sample; k3 = mean(r - log r - 1) with
    r = pi_start/pi_cur is non-negative and much lower variance, so the
    interpretation rule reads k3 and k1 is kept as a cross-check.

    The start policy is swapped into the one registered adapter in place and
    restored before returning, so nothing that syncs weights to vLLM ever sees
    anything but the current policy.
    """
    model = trainer.accelerator.unwrap_model(trainer.model)
    use_adapter = "start" in getattr(model, "peft_config", {})
    if not START_W and not use_adapter:
        return float("nan"), float("nan")
    # The KL is a diagnostic and must never be able to kill a two-hour training
    # run: beside vLLM there is only ~1.5 GiB of headroom, so back off the micro
    # batch on OOM and give up on the step rather than propagating the error.
    for micro in (KL_MICRO, 2, 1):
        try:
            return _kl_once(trainer, model, use_adapter, prompt_ids,
                            completion_ids, micro)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[KL] OOM at micro={micro}; backing off", flush=True)
    torch.cuda.empty_cache()
    return float("nan"), float("nan")


def _kl_once(trainer, model, use_adapter, prompt_ids, completion_ids, micro):
    pad = trainer.processing_class.pad_token_id or 0
    seqs = [list(p) + list(c) for p, c in zip(prompt_ids, completion_ids)]
    npr = [len(p) for p in prompt_ids]
    was_training = model.training
    model.eval()
    params = {n: p for n, p in model.named_parameters() if n in START_W}
    saved = {}
    s1 = s3 = 0.0
    ntok = 0
    try:
        with torch.no_grad():
            cur_all = []
            for i in range(0, len(seqs), micro):
                cur_all.append(_token_logprobs(
                    model, seqs[i:i + micro], pad, npr[i:i + micro]))
            if use_adapter:
                model.set_adapter("start")
            else:
                for n, p in params.items():             # swap in the start policy
                    saved[n] = p.detach().clone()
                    p.copy_(START_W[n].to(p.device, p.dtype))
            ref_all = []
            for i in range(0, len(seqs), micro):
                ref_all.append(_token_logprobs(
                    model, seqs[i:i + micro], pad, npr[i:i + micro]))
            for cur, ref in zip(cur_all, ref_all):
                for a, b in zip(cur, ref):
                    if not a.numel():
                        continue
                    d = (a - b).float()                 # log pi_cur - log pi_start
                    r = torch.exp(-d)                   # pi_start / pi_cur
                    s1 += float(d.sum())
                    s3 += float((r + d - 1.0).sum())
                    ntok += a.numel()
    finally:
        with torch.no_grad():
            if use_adapter:
                model.set_adapter("default")
            for n, p in params.items():                 # always restore
                if n in saved:
                    p.copy_(saved[n])
        if was_training:
            model.train()
    k = max(1, ntok)
    return s1 / k, s3 / k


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
            did = (cfg["mode"] == "joint" and c.finish_reason == "stop"
                   and c.stop_reason == MARKER)
            forced = False
            if not did and cfg["mode"] == "joint" and eps > 0 and rng.random() < eps:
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
                         "cost": cost, "rescuable": None,
                         "clipped": (not did) and c.finish_reason == "length"})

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

        kl_k1, kl_k3 = kl_to_start(trainer, prompt_ids, completion_ids)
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
        # share of SELF-ANSWERS truncated at the cap. A clipped self-answer has
        # no \boxed{} and is scored wrong, so this is the share of the reward
        # that is an artefact; the probe showed it drifts upward during training
        # even when it starts near 2%.
        nself = sum(1 for m in meta if not m["handoff"])
        nclip = sum(1 for m in meta if not m["handoff"] and m.get("clipped"))
        # Share of policy-gradient weight on the first (decision) token, under
        # both TRL aggregations, from the actual completion lengths. 'dapo' is a
        # flat token-mean so a sequence's weight is proportional to its length;
        # 'grpo' normalises per sequence so each gets 1/G regardless of length.
        # The final4 loss check could only bound the grpo figure; here it is exact.
        clens = [len(c) for c in completion_ids]
        tot_tok = sum(clens) or 1
        hand_tok = sum(L for L, m in zip(clens, meta) if m["handoff"])
        share = {
            "first_token_share_dapo": len(clens) / tot_tok,
            "first_token_share_grpo": sum(1.0 / max(1, L) for L in clens) / len(clens),
            "handoff_weight_share_dapo": hand_tok / tot_tok,
            "handoff_weight_share_grpo": nh / len(clens),
            "mean_completion_tokens": tot_tok / len(clens)}
        mixed_chosen = sum(
            0 < sum(m["handoff"] and not m["forced"] for m in gr) < len(gr)
            for gr in groups)
        st = {"step": step, "eps": eps, "n": len(meta), "handoffs": nh, "forced": nf,
              "kl_to_start": kl_k3, "kl_to_start_k1": kl_k1,
              "n_groups": len(groups), "mixed_groups": mixed,
              "self_answers": nself, "clipped_self": nclip,
              "loss_type": cfg.get("loss_type"), **share,
              "clip_rate_self": (nclip / nself) if nself else 0.0,
              "mixed_groups_chosen_only": mixed_chosen,
              "chosen": nh - nf, "mean_reward": float(np.mean(rewards)),
              "acc": float(np.mean([m["correct"] for m in meta])),
              "mean_cost": float(np.mean([m["cost"] for m in meta])),
              # rescue share is deliberately absent here: it needs the small
              # model's correctness per question, which exists only for warm-up
              # questions, and the pool is disjoint from those. The DEV
              # checkpoints report it where eval_base_* makes it well defined.
              }
        st["lam"] = cfg["lam"]
        if cfg.get("dual_target") is not None:
            # dual ascent toward a mean cost budget (E6a): this batch was rewarded at
            # the old lambda, the next one sees the new
            cfg["lam"] = max(0.0, cfg["lam"] + cfg["dual_lr"]
                             * (st["mean_cost"] - cfg["dual_target"]) / cfg["c_big"])
        STATS["steps"].append(st)
        print(f"[ROLLOUT] step={step} eps={eps:.3f} handoff={nh}/{len(meta)} "
              f"(chosen {nh-nf}, forced {nf}) reward={st['mean_reward']:.4f} "
              f"acc={st['acc']:.3f} cost={st['mean_cost']:.0f} "
              f"mixed={mixed}/{len(groups)} clip={nclip}/{nself} "
              f"ftok={share['first_token_share_' + (cfg.get('loss_type') or 'dapo')]:.4f} "
              f"kl_start={kl_k3:.5f} "
              f"(k1 {kl_k1:+.5f})", flush=True)
        json.dump(STATS, open(RUNS / cfg["run_name"] / "rollout_stats.json", "w"),
                  indent=2)
        # V3 needs each completion's reward and handoff, in batch order (deep/credit.py)
        trainer._handoff_batch = {"rewards": rewards, "handoff": [m["handoff"] for m in meta]}
        return {"prompt_ids": prompt_ids, "completion_ids": completion_ids,
                "logprobs": logprobs, "precomputed_reward": rewards}

    return rollout


def tokenizer_for_marker(model_id):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)(MARKER, add_special_tokens=False)["input_ids"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--c-big", type=float, required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.9)
    # TRL 1.14.2 defaults to 'dapo', a flat token-mean in which a 4-token handoff
    # carries ~0.4% of the batch gradient. Left unset the default applies, so
    # final2/3/4 are unaffected.
    ap.add_argument("--loss-type", default=None)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--eps-start", type=float, default=0.0)
    # how the starting policy is held for the KL: in-place weight swap (default),
    # a second registered adapter, or not measured at all
    ap.add_argument("--kl-mode", choices=["swap", "adapter", "off"],
                    default="swap")
    ap.add_argument("--pool", required=True, help="RL prompt pool built from E1's cache")
    ap.add_argument("--mode", choices=["joint", "solver_only"], default="joint")
    ap.add_argument("--dual-target", type=float, default=None,
                    help="mean cost budget; lambda then follows dual ascent from --lam")
    ap.add_argument("--dual-lr", type=float, default=0.5)
    ap.add_argument("--credit", choices=["standard", "decoupled"], default="standard",
                    help="decoupled is V3, deep/credit.py; it runs under loss_type grpo")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=50204)
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    if args.credit == "decoupled":
        if args.loss_type not in (None, "grpo"):
            raise SystemExit("decoupled credit is defined under loss_type grpo")
        args.loss_type = "grpo"

    # read at the first allocation, so it must be set before CUDA is touched;
    # the KL forwards run beside vLLM with ~1.5 GiB spare and fragmentation is
    # what turns that into an OOM
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    guard_gpu()
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out = RUNS / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    pool = read_jsonl(args.pool)
    by_q = {r["question"]: {"gold": r["gold"], "big_correct": r["big_correct"],
                            "big_tokens": r["big_tokens"], "big_text": r["big_text"],
                            "level": r.get("level"), "dataset": "math",
                            "small_wrong_big_right": False}
            for r in pool}
    rng = np.random.default_rng(args.seed)
    n_draw = args.steps * args.prompts_per_step
    draw = [pool[i] for i in rng.integers(0, len(pool), n_draw)]
    print(f"[SETUP] pool {len(pool)} MATH questions; drawing {n_draw} prompts", flush=True)

    ds_rows = [{"prompt": [{"role": "user",
                            "content": f"{r['question']}\n{INSTRUCTION}"}]}
               for r in draw]
    train_ds = Dataset.from_list(ds_rows)

    cfg = {"lam": args.lam, "c_big": args.c_big, "temperature": args.temperature,
           "loss_type": args.loss_type,
           "max_completion_length": args.max_completion_length, "by_q": by_q,
           "eps_start": args.eps_start, "seed": args.seed,
           "run_name": args.run_name, "mode": args.mode,
           "dual_target": args.dual_target, "dual_lr": args.dual_lr}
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
        gradient_checkpointing=True, report_to="none", log_completions=False,
        use_vllm=True, vllm_mode="colocate",
        **({"loss_type": args.loss_type} if args.loss_type else {}))
    os.environ.setdefault("WANDB_PROJECT", "handoff-rl")

    base = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    # second, frozen copy of the same adapter: the starting policy, for the KL
    if args.kl_mode == "swap":
        snapshot_start(model)
    elif args.kl_mode == "adapter":
        model.load_adapter(args.adapter, adapter_name="start", is_trainable=False)
        model.set_adapter("default")
        print("[SETUP] registered a second frozen adapter 'start'", flush=True)
    print(f"[SETUP] starting from {args.adapter}  lambda={args.lam} "
          f"C_big={args.c_big:.1f} lr={args.lr} beta={args.beta} "
          f"eps_start={args.eps_start} steps={args.steps} "
          f"loss_type={args.loss_type or 'TRL default (dapo)'}", flush=True)

    class Ckpt(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):
            s = int(state.global_step)
            if s > 0 and s % args.ckpt_every == 0:
                d = out / f"ckpt-{s}"
                trainer.model.save_pretrained(str(d))
                json.dump(state.log_history, open(out / "log_history.json", "w"))
                print(f"[CKPT] step {s} -> {d}", flush=True)
            return control

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if args.credit == "decoupled":
        from credit import decoupled_trainer
        Trainer = decoupled_trainer(len(tokenizer_for_marker(SMALL_MODEL)))
    else:
        Trainer = GRPOTrainer
    trainer = Trainer(model=model, reward_funcs=reward_precomputed, args=gcfg,
                          train_dataset=train_ds, rollout_func=rollout,
                          callbacks=[Ckpt()])
    trainer.train()
    wall = time.time() - t0
    peak = torch.cuda.max_memory_reserved() / 2**30
    trainer.model.save_pretrained(str(out / "adapter"))
    json.dump(trainer.state.log_history, open(out / "log_history.json", "w"))
    json.dump({"lam": args.lam, "c_big": args.c_big, "steps": args.steps,
               "loss_type": args.loss_type,
               "wall_seconds": wall, "seconds_per_step": wall / max(args.steps, 1),
               "peak_reserved_gib": peak, "eps_start": args.eps_start,
               "prompts_per_step": args.prompts_per_step,
               "num_generations": args.num_generations,
               "mode": args.mode, "dual_target": args.dual_target,
               "dual_lr": args.dual_lr, "final_lam": cfg["lam"], "credit": args.credit,
               "seed": args.seed},
              open(out / "train_summary.json", "w"), indent=2)
    print(f"[DONE] {args.run_name}: {args.steps} steps, {wall/60:.1f} min "
          f"({wall/max(args.steps,1):.1f} s/step), peak {peak:.2f} GiB")
    print(f"[ALERT] {args.run_name} finished | {wall/max(args.steps,1):.1f} s/step")


if __name__ == "__main__":
    main()
