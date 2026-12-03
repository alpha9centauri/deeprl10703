# handoff-rl — handover

For an agent picking this up cold. Written 2026-12-03. Everything below is
either in the repo or reproducible from it.

## 1. The question

A small model (`Qwen/Qwen2.5-1.5B-Instruct`) answers a maths question. A big
model (`Qwen/Qwen2.5-7B-Instruct`) is more accurate and more expensive. Can the
small model learn to recognise the questions it will fail and hand those to the
big model, buying accuracy cheaply?

**Cost rule, used everywhere:** `cost = small_tokens * 1 + big_tokens * 5`.
Wasted small tokens still count.

**The bar that matters.** Handing off a random r% of questions already raises
accuracy, because the big model is better. So the only meaningful question is
whether a system beats **same-rate random routing** — the same handoff rate,
questions chosen by coin flip. Nearly every result in this project is "ties
random". Any analysis that omits this comparator is misleading.

**Restart mode.** On handoff the big model answers the bare question from
scratch; it does not continue the small model's prefix. Established in the
restart test (section 4) and used by everything after it. Because the big
model's answer then depends only on the question, it is precomputed and looked
up, which removes the 7B from the training loop entirely.

## 2. Layout and environments

```
/data_new/vchandr2/handoff-rl/
  scripts/            all code
  data/splits_week5/  the splits (see PROVENANCE.txt)
  runs/main1/         run dirs, checkpoints, per-question eval/test jsonl
  results/{raw,scored,features}/   Week 1-2 and self-routing outputs
  tables/   plots/    analysis outputs
  audit/              run_with_alert.py, per-run logs
  PREREG_*.md         one per phase, committed BEFORE the runs
  tests/              test_rollout_logprobs.py
```

Two conda envs, both under `/data_new/vchandr2/miniconda3/envs/`:
- **`handoff-rl`** — vLLM 0.19.1, analysis, evaluation. Pinned: 0.19.1 is the
  newest with CUDA-12 torch wheels; >=0.20 needs torch >=2.11 (CUDA 13) and the
  driver here is 530.30.02.
- **`handoff-rl-train`** — adds TRL 1.14.2, transformers 5.20.2, peft. Used for
  anything that trains.

`learn-gpu` is a different project's env. Do not touch it.

## 3. Conventions that are not optional

- **GPU jobs** go through `scripts/gpu_run.sh <name> <total> <cmd...>`, which
  runs them under `audit/run_with_alert.py` in a fresh tmux window with a fresh
  `RUN_LOG_NAME`. One GPU job at a time; it refuses if the card is busy and
  waits for memory to actually drain.
- **`generation_config="vllm"`** (offline) or `--generation-config vllm`
  (served) on every generation. Without it Qwen's shipped `do_sample` and
  `repetition_penalty 1.1` silently apply and greedy decoding is not greedy.
- **Pre-register before running.** Every phase has a `PREREG_*.md` committed
  before its first GPU job, with numeric predictions and a success rule.
  Deviations are recorded as dated amendments in the same file, also before
  acting. This is the single most useful habit in the project; several
  conclusions only survived because the rule was fixed in advance.
- **Save raw output before scoring it.**

## 4. What was run, and what is trustworthy

Phases in order. "Beats random?" is on MATH unless stated.

| phase | what | result |
|---|---|---|
| Week 1 | baselines; small alone, big alone, handoff at 25/50/75% cuts | trade-off curve established |
| Week 2 | Router 1 (confidence threshold), Router 2 (logistic regression on 7 features of the small model's own answer) | tie random |
| Week 2b | Router 3 (self-agreement over samples), Router 2+, fixed-budget readout | tie random |
| self-routing | prompt the model to emit a handoff marker | **1 handoff in 7,973**; 88% format non-compliance |
| main1 | E2 supervised warm-up, then E3 GRPO | learns the action, not the selection; ties random |
| **restart** | big model continues the prefix vs restarts | **restart 51.3% vs continue 37.4%, +13.9** |
| final1 | rescue-aware warm-up labels (R-immediate, R-early) | best so far, still ties random |
| final2 | lambda sweep 0.1/0.3/1.0, 400 steps | no lambda effect |
| final3 | lr 10x, beta on/off; found the 512-token truncation issue | beta=0 diverges to a 1-token policy |
| final4 | clean lambda sweep at cap 2048 | no lambda effect; run-to-run noise >= the lambda effect |
| TEST | held-out Week 5 split, Holm-corrected | best checkpoint **+2.25 over random, p=0.0003** |
| final5 | `loss_type='grpo'` instead of the default | lambda=0.1 extinguished the handoff action in 4 steps |
| final6 | **3 fresh seeds of the winning recipe** | **+2.20, -0.20, +0.54** vs the original +2.25; mean +1.20, CI spans zero |
| final7 | first re-run after the IS fix (section 5) | both lambdas collapsed to 0% handoff, below 1.5B alone |

### The central finding

On the questions the warm-up chooses to hand off (115 MATH DEV questions):

| | accuracy |
|---|---|
| small model alone | 31.3% |
| big model, continuing the prefix | 37.4% |
| big model, restarting | **51.3%** |
| big model on an average question | **81.7%** |

The router *is* selecting its own failures — that part works. But those
questions are hard for **both** models, so rescuing them buys far less than
rescuing a random question would. This explains every null in the project and
is unaffected by the bug below. `tables/restart_handoff_only.csv`.

### Router 2 is the baseline that was never beaten

A logistic regression on seven features of the small model's finished answer
(`mean_logprob, min_logprob, boxed_mean_logprob, gen_tokens, has_boxed,
hit_cap, question_tokens`), fitted on DEV. At **matched handoff rate** it beats
the RL checkpoints by ~2 points; at **matched cost** they tie. It spends more
because it decides *after* generating the answer, so it always pays for it,
while the RL policy decides before generating. See `tables/test_*.csv`.

## 5. The bug — read this before trusting any RL number

Found by Cady He, verified here, fixed in `7c16c52`.

The rollout never passed `logprobs` to vLLM's `SamplingParams`, so `c.logprobs`
was `None` and the fallback wrote **0.0 for every token**. TRL 1.14.2 has
`vllm_importance_sampling_correction=True` by default and multiplies each
completion's loss by `exp(sum(policy_logprob - sampling_logprob))`. With the
sampling side pinned at zero that weight becomes the completion's own
probability: ~1e-39 for a 600-token self-answer, ~0.13 for the 4-token handoff
marker. Short completions dominated the gradient.

**The evidence was in the logs the whole time.** TRL records
`sampling/importance_sampling_ratio`; on-policy it should be ~1.0:

| run | mean | min |
|---|---|---|
| final2, final3, final4, final6 | ~0.002 | 0.0 |
| **final7 (after the fix)** | **0.90** | 0.28 |

**Affected:** `main1_e3.py` (still unfixed), `final2_grpo.py`, `final3_grpo.py`
— so main1 E3, final2, final3, final4, final5, final6.
**Unaffected:** Week 1 baselines, Week 2/2b routers, self-routing, the restart
test, the supervised warm-ups (no rollout), and every evaluation script.

`tests/test_rollout_logprobs.py` runs the real `rollout()` from both scripts
against a fake vLLM and asserts every IS ratio is 1. It fails on the parent
commit with `0.0 != -0.2`.

**A second error of mine, corrected:** the final3 NOTE claimed the 2048 cap
left 33% of self-answers truncated. That was a derivation mistake — TRL's
`completions/clipped_ratio` counts completions that do not end in EOS, and
every handoff ends with the appended marker, so at cap 2048 the ratio is
essentially the handoff rate. Direct instrumentation (`clip_rate_self`, added
in final4) measures **1.3-1.6%**. The cap fix worked.

## 6. Traps that cost real time

1. **`run_with_alert.py` chdirs into `audit/`.** Every path handed to it must
   be absolute. A relative path killed a run instantly with `[Errno 2]`.
2. **`gpu_run.sh` returns 0 once it dispatches into tmux**, not when the job
   succeeds. A job that dies a second later still looks launched. Always wait
   for `WRAPPER_EXIT` in the wrapper log.
3. **The prompt draw depends on `--steps`**: `n_draw = steps * prompts_per_step`
   from one seeded generator, so a 25-step run and a 100-step run see different
   questions *at the same seed*. Runs with different `--steps` are not
   comparable step-for-step.
4. **Training is not reproducible run-to-run.** Identical config, identical
   seed: 1 of 100 steps matched. MATH DEV handoff rate ranged 0-33.6% across
   four runs of one setting. **Any single-run number here is meaningless
   without seeds.** This is the most important practical lesson in the project.
5. **TRL's `RepeatSampler` pre-repeats each prompt `num_generations` times**, so
   the rollout must return exactly one completion per row (`n=1`).
6. **vLLM 0.19.1's LoRA path OOMs** inside a compiled graph even with the GPU
   idle. Merge adapters to standalone weights first (`scripts/main1_merge.py`)
   and point the evaluator at `--model-path`.
7. **`pkill -f <pattern>` matches the shell running it.** It killed my own
   session twice. Match on a PID, or exclude `bash -c`.
8. `prompt_logprobs` needs `gpu_memory_utilization=0.60`,
   `max_num_batched_tokens=2048`, `enforce_eager` or it OOMs.

## 7. State as of 2026-12-03

Nothing running. Everything is on branch `handoff-rl-results` of
`alpha9centauri/deeprl10703` at `0d29a64`, including per-question MATH and
GSM8K TEST outputs for 1.5B alone, 7B alone, R-immediate and the best
checkpoint. Model weights are local only.

Per-phase deliverables with their own NOTE.md are in `~/outbox/<date>_<phase>/`
and uploaded as `gpu5-outbox/<date>_<phase>`.

## 8. If you continue this

The honest position: **no routing result in this project has survived
scrutiny.** The one that looked solid (+2.25, held out, Holm-corrected) did not
replicate across seeds, and the RL runs behind it carried the gradient bug.

What the evidence actually supports:
- restart beats continue, clearly;
- the small model's flagged questions are hard for both models, which caps how
  much any router of this kind can win;
- a seven-feature logistic regression matches the RL at equal cost.

What I would not do again: another sweep over lambda, learning rate, or loss
type. Four phases did that and the diagnosis in section 4 explains why they
could not have worked.

What is actually open:
1. **Seeds, always.** 3+ per setting, before believing any difference.
2. **The handoff action is unstable** — it goes to 0% within a few steps at some
   seeds, and did so at both lambdas in final7 after the fix. Understanding
   that (entropy floor on the decision token? more samples per prompt? take the
   decision out of the token stream?) is the real blocker.
3. **Fix `main1_e3.py`** the same way if anything revisits main1.
4. A **question-only probe**: can *anything* predict from the question text
   alone which questions the small model fails and the big model solves? If
   that ceiling is low, the whole approach is capped and section 4 is the
   finding, not a disappointment.
