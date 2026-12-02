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

### 2026-12-02 01:00: the orchestrator ran twice

Modal restarted `wave1_remote` about two minutes after launch, and the restarted copy
spawned all 39 training runs again. The first batch finished cleanly between 20:00 and
00:49. The duplicates queued behind it, since about 10 A100s run at once, and from 23:49
began overwriting the seed-0 run folders.

- **Cancelled** the 28 duplicates still queued at 01:04, before they wrote anything.
- **Let 11 duplicates finish:** `e2-v1-l0.1-s0`, finished, and 10 others that were
  running. Those 10 had already overwritten `rollout_stats.json`, and most had overwritten
  `ckpt-25`, so only a complete rerun leaves each folder consistent. Seed 0 of these 11 runs
  is therefore the rerun, with the same configuration and seed. The other 28 runs are the
  first batch, untouched.
- **Dev evaluations** of the 28 untouched runs were launched separately
  (`modal_train.py::dev_evals`). The surviving orchestrator evaluates the 11 reruns as they
  finish. A local guard cancels any training call a further restart might spawn.
- **Cost:** about 13 A100-hours spent on duplicates.
- **Wave 2's orchestrator must skip any run whose `train_summary.json` already exists**, so
  a restart cannot spawn duplicates.

### Training-side first look, before any dev evaluation

These are rollout statistics, at temperature 0.9 on 8 questions per step, from the 28 runs
not overwritten. The dev evaluation is the test.

- **The handoff rate ends near zero in every fixed-λ arm, V3 included.** It is under 1% over
  steps 90 to 99 in all E2 runs at λ = 0.1, the λ at which E1's best question-only policy
  hands off about 70% of the time.
- **E6a's dual ascent shows the rate behaving like a single switch, not a per-question
  decision.** With λ driven to 0, the rate climbs to 40 to 64 of 64 rollouts. Then spending
  overshoots the budget, λ rises as high as 1.5, and the rate collapses. One run never hands
  off again after step 45, even with λ back at 0 for the rest of training. Others swing back.
- **Nothing else moves much.** At lr 2e-5 the KL to the warm-up stays under 0.01, and solo
  accuracy shows no trend that the 8-question noise can resolve.

## Wave 1 on dev (2026-12-02 03:00)

All 39 runs finished with exit 0, and every checkpoint has a full 1,500-question dev
evaluation: 3 checkpoints per run, plus marker-blocked evaluations for E5's arms. No run
tripped the collapse guard. Mean importance-sampling ratio was 0.88 to 0.91 in every run.
Scored by `deep/score_eval.py` into `deep_checkpoints.csv`.

**The greedy dev handoff rate is 0.0% at every checkpoint of every E2 run**: all 24
runs, all three variants, at λ = 0.1, 0.3 and 1.0. The warm start W_R, greedy, hands off
on 2.9% of dev, so the decision began rare and RL removed it.

| | handoff on dev, greedy | solo accuracy | dev reward at the arm's λ | E1 on dev, same λ |
|---|---|---|---|---|
| W_R, the start | 2.9% | 60.7, marker blocked | | |
| E2, λ 0.1, V1 / V2 / V3 | 0 / 0 / 0 | 62.6 / 62.0 / 61.4 | 0.608 / 0.601 / 0.595 | 1.5B alone 0.601; **A1 0.718** |
| E2, λ 1.0, V1 / V2 / V3 | 0 / 0 / 0 | 62.7 / 62.3 / 61.0 | 0.449 / 0.439 / 0.431 | 1.5B alone 0.425; A1 never hands off |
| E4a, V2 / V3 | 0 / 0.2% | 62.6 / 63.3 | 0.570 / 0.576 | 1.5B alone 0.562 |
| E5 solver-only | blocked | 63.4 | 0.581 | |
| E6a, B 1,000 / 1,800, final | 0.4% / 0% mean | 62.6 / 61.8 | | cost 607 / 603 against B |

Rows are across-seed means at each run's dev-selected checkpoint (E6a: ckpt-100).

- **E2: every policy converged to never handing off.** That is right at λ = 1.0. At
  λ = 0.1 it leaves about 11 reward points on the table against A1: the 7B's
  20-point accuracy advantage, at a price the reward says is worth paying. **H2.1 to H2.3
  cannot resolve.** Both sides of each test are 0.0% in all 6 runs, so the swing is 0 for
  every variant. That is below the "surprised outside" range for V2 and V3. This is the
  preregistered "what would change our minds" case: GRPO cannot learn this decision even
  on a correct gradient.
- **E6a: dual ascent could not force it either.** With spending far under budget, λ hits
  its floor of 0 within a few steps. The rate then swings between near 0 and near 100%
  (checkpoint 50 of `e6a-b1800-s0` hands off on 76% of dev, and checkpoint 25 of
  `e6a-b1800-s2` on 43%), overshoots, and is driven back to zero. Final mean cost is
  about 605 against budgets of 1,000 and 1,800, so H6 will fail on test.
- **E4a: W_S's handoffs, all mid-solution (100% of its 5.3%), were abandoned** in 5 of 6
  runs, and are under 0.5% in the sixth. That is the preregistered "E4a abandons
  mid-solution handoffs" case.
- **E5: solo accuracy barely moved anywhere.** Blocked dev accuracy is 59.6 to 63.4 for
  every arm and warm-up. The base model is 62.1.

Test evaluation of each run's dev-selected checkpoint, once, launched 03:20
(`modal_train.py::evals --split test`).

## Wave 1 on test: the preregistered tests (2026-12-02)

Each run was evaluated once on test (4,500), at its dev-selected checkpoint. Tests computed
by `deep/wave1_tests.py` into `wave1_tests.json`. Rewards are × 100, and intervals are
across 3 seeds.

| test | result | predicted | |
|---|---|---|---|
| **H2.1 to H2.3**, handoff rate higher at λ 0.1 than at 1.0 | 0.0% at both λ in all 18 runs, for every variant: swing 0 | swings of 20, 40 and 55 points; V2 and V3 resolve | **not resolved**; V2 and V3 outside their ranges |
| V3 regret against A1, λ 0.3 | +0.60 | +0.5 (−1 to +2) | as predicted |
| **H4**, E4a (V3, chosen on dev) minus E2's V3, λ 0.3 | +0.47 [−0.78, +1.72]; paired bootstrap [−0.30, +1.24] | +0.8, interval includes 0 | as predicted. Both hand off on under 0.2% of test, so this compares two solvers |
| **H5.L1 to L5**, joint (V2, chosen on dev) minus solver-only, solo accuracy | −1.5, −1.5, −0.9, +0.1, +0.7 points; Holm p ≥ 0.40 | none resolved | as predicted. Neither curriculum nor learned helplessness |
| **H6**, E6a test cost within 15% of B | 0 of 6: cost 593 to 648 against 1,000 and 615 against 1,800 | holds | **fails** |
| E6a final λ | 0 in 5 of 6 runs, 0.02 in one | 0.45 (B 1,000), 0.25 (B 1,800) | outside both ranges |

**By arm, test, at each arm's λ:**

| | λ 0.1 | λ 0.3 | λ 1.0 |
|---|---|---|---|
| E2 minus never asking (V1 / V2 / V3) | −1.0 / −1.0 / −0.4 | — / −0.7 / −0.7 | +0.7 / +0.1 / −1.0 |
| E2 regret against A1 | 12.4 / 12.3 / 11.8 | — / 0.6 / 0.6 | −0.7 / −0.1 / +1.0 |
| E2 regret against the hindsight oracle | about 21.5 | about 17.5 | 5.3 to 7.1 |

**What test adds to dev.**

- **Every trained policy is a solver that never asks.** The few points of difference from
  never asking come from the solver. RL-trained solo accuracy is 53.0 to 55.2 against the
  base model's 55.7, so 100 steps at lr 2e-5 cost about a point of accuracy rather than
  adding one.
- **E5's question, better or lazier, has no answer here.** The handoff disappeared early,
  so joint training never had a partner to lean on.
- **E6a's budget was never binding.** Dual ascent cannot push λ below 0, and at λ = 0 the
  policy still stopped handing off, so spending stayed at the solver's own cost.
