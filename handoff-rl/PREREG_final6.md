# final6 — seeds for the headline result

Committed **before any final6 training run**. Time at writing:
**2026-11-30 14:10 PST**.

## Why

The project's one positive result is final4 `lambda=0.1 ckpt-25`: MATH TEST
accuracy 64.29% at 33.6% handoff, **+2.25 over same-rate random**, Holm
p = 0.0003. It rests on a **single run**, and this project has measured large
run-to-run variation at identical settings — 1.35 points of best-checkpoint
excess and up to 16.7 points of handoff rate between two
configuration-identical runs. final4's own conclusion was that several seeds
per setting are needed before any per-setting number means anything. This
phase does that for the headline.

It also removes a second source of inflation. The original checkpoint was
**selected**: best of four checkpoints, in the arm that happened to look best
of three lambdas. **Each new seed's step-25 checkpoint is used as-is, with no
DEV selection** — there is nothing to select from, since step 25 is the only
checkpoint saved.

## Runs

Three, sequential, identical to final4 `lambda=0.1` except the seed:

```
--adapter runs/main1/final1-rimmediate/adapter  --lam 0.1 --c-big 2210.64
--lr 2e-4 --beta 0.04 --eps-start 0 --micro-batch 1
--temperature 0.9 --max-completion-length 2048
--steps 25 --ckpt-every 25        (loss_type unset -> TRL default 'dapo')
seeds 50205, 50206, 50207         (final4 used 50204)
```

Same collapse guard (mean completion length < 50 tokens, or rollout accuracy
< 0.4, for 10 consecutive steps).

**A caveat about pooling the original run, recorded now.** The prompt draw is
`n_draw = steps * prompts_per_step` from one seeded generator, so a 25-step run
draws 200 prompts where final4's 100-step run drew 800. Even at the same seed
the two see different prompt sequences. The three new runs are therefore an
exact like-for-like set among themselves, while the original is a fourth sample
of a *slightly* differently-constructed process. Both readings are reported:
the 4-run test the brief asks for, and the 3-new-seed mean, which is free of
this caveat.

## Primary test

> Mean MATH TEST excess over same-rate random across the three new seeds **plus
> the original final4 lambda=0.1 run**, against zero, with a 95% CI **across
> runs** (t-interval, 3 degrees of freedom).

This is a test of the *setting*, not of a checkpoint: the unit of analysis is a
training run. The within-run paired bootstrap (B = 10,000) is still reported per
seed, but it answers a different question and cannot speak to seed variation.

## Predictions

| run | MATH TEST excess over same-rate random |
|---|---|
| seed 50205 | **+1.2** |
| seed 50206 | **+0.6** |
| seed 50207 | **+1.6** |
| final4 seed 50204 (known) | +2.25 |

- **4-run mean +1.41**, sd ~0.69, 95% CI across runs ~**[+0.31, +2.51]** ->
  **PASS**, excludes zero but not comfortably.
- **3-new-seed mean +1.13**, 95% CI ~**[-0.12, +2.38]** -> **includes zero**,
  inconclusive on its own.

That split is the sharp prediction: the headline survives pooling with its
original run and does not survive on fresh seeds alone. I expect regression
from +2.25 because the original was selected and these are not.

Also predicted: MATH TEST handoff rates **25-40%** across seeds, a spread of at
least **10 points** between the lowest and highest seed; GSM8K TEST excess
**between -1 and +1.5** for every seed (the GSM8K story has been flat for every
checkpoint except runA ckpt-100); the GRPO-over-warm-up difference-in-differences
vs R-immediate **positive for 2 of 3 seeds**, mean about **+1.0**; no run
tripping the collapse guard.

## What would change my mind

- All three new seeds at or above +2.0: the headline is robust and the
  selection worry was overstated.
- Any seed **negative**: a single run of this setting can land on the wrong
  side of random, and no single-run result from this project should be
  reported without seeds.
- A handoff-rate spread above 20 points across seeds: the setting does not even
  determine the operating point, let alone the gain.

## Reported regardless (CPU-only, from existing artefacts)

MATH TEST accuracy of `final3-runD/ckpt-25`; the LoRA configuration of
R-immediate and the GRPO runs; and GSM8K TEST handoff rate, accuracy and excess
for every checkpoint already in the test table.
