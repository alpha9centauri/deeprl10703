# Final phase part 3 — can GRPO move the handoff rate at all?

Committed **before any training run**. Time at writing: **2026-11-24 19:55 PST**.
Deadline: Wed 25 Nov 10:00 ET (07:00 PST).

## The question

final2 swept lambda = 0.1 / 0.3 / 1.0 and nothing moved: all twelve checkpoints
landed inside 10.8-13.3% handoff, 65.3-67.0% accuracy, 1001-1088 cost on MATH
DEV, with the R-immediate start point (12.6% / 66.80 / 1047.7) inside that range
on every axis. That is suspicious at lambda=1.0, where the arithmetic says
handing off should be clearly net-negative:

- a MATH handoff costs about `5 x 440 = 2,200`, i.e. `1.0 x 2200/2210.64 = 0.995`
  of reward; not handing off costs about `600/2210.64 = 0.27`
- so the cost differential is about **-0.72**, against an average accuracy gain
  from the 7B of about **+0.18**

A policy that could move should have cut handoffs toward zero at lambda=1.0. It
did not. Two explanations remain, and this phase separates them:

- **(a) no usable signal** — the reward reaches the policy but carries nothing
  the 1.5B can act on
- **(b) update too small** — lr 2e-5 on LoRA with beta 0.04 never moved the
  weights far enough to matter

The group-mix diagnostic already ruled out a third explanation (that GRPO saw no
within-group contrast): ~72% of prompt groups contain both decisions, before and
after training.

## Setup

Both runs: restart mode, same prompt pool (`final2_pool.jsonl`), same precomputed
7B answers, `C_big = 2,210.64`, 8 prompts x 8 generations = 64 per step,
temperature 0.9, max completion 512, starting from
`runs/main1/final1-rimmediate/adapter`, **lambda = 1.0**, **epsilon = 0 (no
forced exploration)**, 200 steps, checkpoints at 100 and 200.

| run | lr | beta |
|---|---|---|
| A | 2e-4 | 0.04 |
| B | 2e-4 | 0 |

**Deviation from the brief, agreed with the user: one GPU, not two.** GPU 1 is in
use, so the runs are sequential on GPU 0 (A then B) rather than parallel. Nothing
else changes; at ~28-30 s/step, 2 x 200 steps is about 3h20m.

### KL: which KL, and why final2's number is not directly comparable

final2 loaded a single adapter, so TRL's reference policy was the **base**
Qwen2.5-1.5B with adapters disabled -- not R-immediate. Its logged `kl` is
therefore KL-to-base, and it was **0.00133 (first 10 steps), 0.00057 (last 50),
max 0.00640** at lambda=1.0.

This phase logs **both**, per step:

- `kl` from TRL (to base) -- directly comparable to final2's numbers above
- `kl_to_start` (to R-immediate, the actual starting policy) -- what the
  interpretation rule is about, computed as the mean over sampled tokens of
  `log pi_current - log pi_start`, both from the trainer's own forward pass with
  the LoRA adapter swapped, so the two logprobs are numerically consistent

Run B has beta = 0, so TRL logs no `kl` for it; `kl_to_start` is the only KL
available there, which is the main reason it is computed explicitly.

## Predictions, MATH DEV (1,000 questions)

Reference points: R-immediate 12.6% / 66.80 / 1047.7; 1.5B alone 63.40 / 608.5;
7B alone 81.70 / 3117.0.

| run | step | handoff | accuracy | mean cost |
|---|---|---|---|---|
| A (lr 2e-4, beta 0.04) | 100 | **4%** | **64.2** | **700** |
| A | 200 | **2%** | **63.8** | **655** |
| B (lr 2e-4, beta 0) | 100 | **2%** | **63.8** | **660** |
| B | 200 | **0.5%** | **63.4** | **620** |

GSM8K (start 2.8% / 87.0 / 341.8): I predict handoff falls to ~0.5% at A/200 and
~0% at B/200, accuracy ~86.2 (1.5B alone is 86.2), cost ~295.

KL: I predict `kl_to_start` reaches **0.02-0.10** per token by step 200 in run A
and **higher, 0.05-0.3**, in run B, i.e. one to two orders of magnitude above
final2's 0.0006. I expect TRL's `kl` (to base) in run A to rise above final2's
0.006 maximum.

Rescue share: I predict it stays near 29% or becomes undefined/noisy once the
handoff count drops below ~20 questions. **At a 2% handoff rate the rescue share
is computed over ~20 questions and its confidence interval is wide; I will not
read anything into changes in it.**

**Predicted interpretation case: the first one — "mainly an update-size
problem".** I expect handoff rate below 8% at both checkpoints of both runs.

## Interpretation rule (fixed before running)

1. **If MATH DEV handoff rate falls below 8% at either checkpoint of either
   run** -> the earlier null was mainly an **update-size** problem.
2. **If it stays within 10-15% for both runs at both checkpoints, with KL clearly
   above final2's** -> the policy moves, but not on the handoff decision.
3. **If KL stays near final2's** -> the update is still not reaching the policy.

Cases 2 and 3 are distinguished by KL, so the comparison must be like-for-like:
`kl` (to base) against final2's `kl` (to base). "Clearly above" means the last-50-step
mean exceeds **0.006**, final2's lambda=1.0 maximum, i.e. at least a 10x rise on
its 0.0006 mean.

If a run produces a handoff rate below 8% **and** accuracy below 1.5B-alone
(63.40), I will report it as the cost term winning by degrading the policy, not
as a routing improvement -- cutting handoffs to zero is trivially achievable and
is only interesting if accuracy holds up.

## What would make me doubt the result

- Accuracy collapsing far below 63.40 (say under 55): lr 2e-4 with beta=0 has
  broken the model rather than changed its routing, and the KL number then says
  nothing about the handoff decision specifically.
- `kl_to_start` large while the handoff rate is unchanged **and** the generated
  text is visibly degraded: the update moved the policy somewhere useless.
- Handoff rate going **up** at lambda=1.0: the reward sign would be wrong
  somewhere, and I would check the cost arithmetic before reporting anything.

---

# Addendum — run C, the truncation-corrected run

Committed **before run C is launched**. Time at writing: **2026-11-24 22:15 PST**.

## Why this run exists

Run A came out backwards: at lambda=1.0 the chosen handoff rate **rose** 11.2% ->
27.8%, which the prereg above listed as a doubt-condition requiring the cost
arithmetic to be checked before reporting. The check found a reward bug, not a
GRPO result.

**Training caps self-answers at `max_completion_length = 512` and scores a
truncated answer as wrong. Evaluation allows 2,048.** On MATH DEV only 4% of
self-answers (35 of 874) reach 2,048, mean length 577 and p90 1,049 — so a 512
cap cuts off about 40% of them, and a cut-off solution has no `\boxed{}`, so
`score_answer` marks it incorrect with no finish-reason check. During run A the
clipped share of self-answers went from **43% to 67%**. At lambda=1.0:

```
handoff (7B answers)          R = 0.830 - 2204/2211 = -0.167
no handoff, finishes          R = 0.634 -  600/2211 = +0.363
no handoff, TRUNCATED at 512  R = 0.000 -  512/2211 = -0.232
```

Handing off beats being truncated, so the policy did exactly what the reward
asked. The reward was wrong.

## Which phases share the bug

| phase | cap | truncated answers scored wrong? |
|---|---|---|
| main1 E3 | 512 generation | **yes** |
| final2, all three lambdas | 512 generation | **yes** (no flag passed on any launch; the 512 default applied, and its logged `clipped_ratio` was 0.4375) |
| final3 runs A and B | 512 generation | **yes** |
| **R-immediate warm-up** (`final1_train.py`) | **1,536 on prompt+target, SFT** | **no** — over-length examples are **dropped** (`continue`), not truncated and mislabelled |

So the warm-up carries a different and milder bias: it never *saw* questions
needing more than 1,536 tokens, rather than being taught that they fail. Every
GRPO phase to date carries the scoring bug.

## Run C

Same restart setup, same pool, same precomputed 7B answers, C_big = 2,210.64,
8 x 8 = 64 per step, starting from R-immediate, **lambda = 0.3**, **beta = 0**,
**lr 2e-4**, **epsilon = 0**, 200 steps, checkpoints at 100 and 200,
**`max_completion_length = 2048` to match evaluation exactly**. GPU 0, after run
B and its evaluations. `--micro-batch 1`, because 2,048 tokens at micro-batch 1
is the same token count per backward as the 512/micro-batch-4 configuration that
fit in 20.2 GiB.

Fallback agreed with the user: if 2,048 cannot finish training **and**
evaluation by 06:30 PST, drop to 1,024 and report the measured clip rate.

lambda = 0.3 rather than 1.0 because at lambda=1.0 the optimum is near-zero
handoffs even with a correct reward. At 0.3 the two actions are nearly tied on
average, which is the regime where selectivity, if the policy has any, should
show:

```
handoff            R = 0.830 - 0.3*2204/2211 = +0.531
self-answer, 2048  R = 0.634 - 0.3* 600/2211 = +0.553
```

A 0.022 gap. An indifferent policy drifts slowly; a selective one should beat
both by handing off exactly where it would have failed.

## Predictions, MATH DEV (1,000)

Reference: R-immediate 12.6% / 66.80 / 1047.7; 1.5B alone 63.40 / 608.5.

| step | handoff | accuracy | mean cost |
|---|---|---|---|
| 100 | **6%** | **64.8** | **790** |
| 200 | **4%** | **64.3** | **720** |

GSM8K: handoff ~1% at step 200, accuracy ~86.3, cost ~305.

**Clip rate during training: I predict 4-8%**, matching evaluation's 4%. If it
is materially higher the fix did not take and the run should be discarded.

KL: beta=0 and lr 2e-4, so I expect `kl_to_start` **above 0.03**, in line with
run B's 0.045 at step 18, and far above final2's 0.0006.

**Predicted outcome on the success criteria: still no win.** I predict run C
moves the handoff rate substantially — the fixed reward plus no KL anchor should
see to that — but that both checkpoints sit **on** the same-rate random line,
with the paired-bootstrap accuracy CI against same-rate random including zero at
both steps. That is the fourth phase in a row predicting selection does not work;
I am stating it plainly rather than hedging.

## What would change my mind

- Accuracy **above** the random line at its own cost with the CI excluding zero:
  the truncation bug was masking a real signal all along, and final2's null
  should be rerun at 2,048 before anything else is concluded.
- Handoff rate **rising** again at lambda=0.3 with a 2,048 cap and a clip rate
  near 4%: the reward is still not saying what I think it says, and I would stop
  and re-derive it rather than report a third contaminated run.
- Accuracy below 63.40 (1.5B alone) at a near-zero handoff rate: beta=0 at lr
  2e-4 has degraded the policy, and the run says nothing about routing.

---

# Addendum — run D, the corrected reward with the KL anchor restored

Committed **before run D is launched**. Time at writing: **2026-11-25 01:55 PST**.

## Why

Run C (lambda 0.3, beta 0, lr 2e-4, cap 2048) **collapsed to a one-token policy**,
exactly as run B did, and there is no usable checkpoint anywhere in it:

| step | chosen handoff | rollout acc | mean length | kl_to_start |
|---|---|---|---|---|
| 0 | 26.6% | 0.922 | 243 | 0.000 |
| 36 | 0.0% | 0.969 | 272 | 0.122 |
| 46 | 0.0% | 0.375 | 229 | 0.179 |
| 56 | 0.0% | 0.000 | 3 | 8.196 |
| 66+ | 0.0% | 0.000 | 1 | 27.3 |

Its earliest checkpoint, step 25, already scores **60.20 on MATH DEV at a 0%
handoff rate — below 1.5B alone (63.40)**. So the run is degraded before its
first checkpoint and tells us nothing about routing.

This is **not** reward hacking. At lambda=0.3 with a 2,048 cap, silence scores
-0.000 against +0.553 for answering, so the degenerate policy is far from
optimal under this reward. It is optimisation divergence: KL to the start point
climbs steadily to 0.18 and then explodes to 27. Run A, same lr, beta=0.04,
never did this. **beta is what prevents divergence**, and removing it destroys
the policy whether or not the reward is correct.

## Deviation from the brief, and why

The user specified beta = 0 for the corrected run. Run C shows beta = 0 at
lr 2e-4 cannot answer the question it was for, because the policy is destroyed
before the first checkpoint. Run D therefore restores **beta = 0.04**, the only
setting observed to stay stable at this learning rate, and is the configuration
that actually tests whether a truncation-corrected reward changes routing.
Reported as a deviation, not as the requested run.

**Run D**: restart mode, same pool and precomputed 7B answers, C_big = 2,210.64,
8 x 8 = 64 per step, from R-immediate, **lambda 0.3, lr 2e-4, beta 0.04,
epsilon 0, cap 2048, micro-batch 1, 100 steps, checkpoints every 25**. GPU 0.
100 rather than 200 steps so that training and evaluation finish before 06:30.
The collapse watchdog runs alongside, with the bug that silenced it on run C
fixed (it indexed the length series before TRL had written any, died on its
first poll, and guarded nothing).

## Predictions, MATH DEV (1,000)

Reference: R-immediate 12.6% / 66.80 / 1047.7; 1.5B alone 63.40 / 608.5.
Run A step 100 (the 512-cap run) reached 29.2% / 70.70 / 1568.

| step | handoff | accuracy | mean cost |
|---|---|---|---|
| 50 | **9%** | **65.9** | **900** |
| 100 | **7%** | **65.4** | **840** |

Clip rate during training: **4-8%**. kl_to_start at step 100: **0.01-0.05** —
above run A's 0.002 because the cap is longer and the reward now rewards
finishing, but far below the divergence range.

**Predicted outcome: still no win.** I predict both checkpoints sit on the
same-rate random line with the accuracy CI against it including zero. The
handoff rate should fall rather than rise, because with truncation fixed
self-answering is worth +0.553 against +0.531 for handing off — the reverse of
the 512-cap incentive that pushed run A up to 29%.

If instead accuracy lands **above** the random line with the CI excluding zero,
the truncation bug was masking a real signal for three phases and final2's
lambda sweep must be rerun at 2,048 before anything in it is believed.
