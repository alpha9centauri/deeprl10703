# Deep RL phase: running log

What happened between the preregistration and the results, in order, so every decision
can be checked against what was known when it was made.

## 2026-12-01 to 02: setup

- **Preregistration** committed before any data or training: `e605538`.
- **Warm-ups**, W_R, W_S and W_0, all pass their epoch-1 gate:

  | warm-up | label handoff share | held-out handoff after epoch 1 | gate |
  |---|---|---|---|
  | W_R | 19.1% | 31.6% | pass |
  | W_S | 20.5% | 11.5% | pass, narrowly |
  | W_0 | 0% | 0% | pass |

  W_S's figure is a lower bound: the gate generates only 400 tokens and misses later
  handoffs.

## Engineering smoke test

3 steps each, lr 1e-4, λ = 0.3, seed 0. Every code path ran: V1, V3, solver-only, dual
ascent, and evaluation.

- **The importance-sampling fix holds in training.** TRL's
  `sampling/importance_sampling_ratio/mean` reads 0.90 to 0.96. The bug would put it near
  zero for long answers. The shortfall from 1.0 is numeric mismatch between vLLM and the
  trainer accumulated over about 600 tokens.
- **Dual ascent moves λ as designed:** 0.30, then 0.26, then 0.18, with spending under a
  budget of 1,000.
- **The handoff rate fell from 9.4% to 0% after one step** in all three handoff-capable
  configurations. That prompted Amendment 1 (`689338a`), committed before the pilot: add
  λ = 0.1 to the pilot, and treat extinguished handoffs there as failure.

## Learning-rate pilot, as amended

V1, seed 0, 25 steps.

| lr | λ | rollout handoff rate by step | outcome |
|---|---|---|---|
| 1e-4 | 0.3 | 2% → **53%** → 19% → 8% → **0% from step 4 to 25** | extinguished |
| 1e-4 | 0.1 | 2% → **53%** → 48% → 11% → **0% from step 4 to 25** | **extinguished at 0.1: fails** |
| 2e-5 | 0.3 | between 0% and 16%, mean 4.2% | alive |
| 2e-5 | 0.1 | between 0% and 17%, mean 5.7%, never 10 zeros in a row | alive: passes |

**Decision: lr 2e-5**, by the amended rule. At 1e-4 a single step swings the policy from
handing off almost never to half the time, and three steps later it stops handing off for
good, even at λ = 0.1, where E1's best question-only policy hands off about 70% of the time.

**Two things to carry into reading E2.**

- **Per-step handoff rates are noisy.** Each step samples only 8 distinct questions, 8
  times each, so a step's rate reflects which 8 questions were drawn. Dev evaluation, on
  1,500 questions, greedy, is the measure.
- **At 2e-5, the rate drifts down at λ = 0.1 as well as at 0.3**, toward a few percent,
  well below the 70% the best question-only policy uses at 0.1. A candidate mechanism,
  written down now so E2 can test it: GRPO judges a handoff against the self-answers to
  the same question. On the many questions the 1.5B usually solves, a handoff loses to them
  even when λ is small, so the shared marker token is pushed down on most prompts and up
  on few.

**Speed:** 43 to 46 s per step, about 75 minutes per 100-step run, peak 44 to 47 GiB on an
A100-80GB.

## Wave 1

Launched 2026-12-01 20:00 ET at lr 2e-5. All 39 preregistered runs, plus dev evaluation
of every checkpoint and of the three warm-ups, orchestrated in the cloud by
`modal_train.wave1_remote` (function call `fc-01M8T497E0EEAEZ6P7T5E1Y1AF`). The summary
lands in `rl-coop-deep:/wave1_summary.json`.
