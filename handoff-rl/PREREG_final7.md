# final7 — does lambda move the handoff rate once the IS ratios are right?

Committed **before any final7 run**. Time at writing: **2026-12-01 15:40 PST**.

## Why

Every GRPO phase (final2-final6) ran with the rollout reporting 0.0 for every
sampling logprob. TRL 1.14.2's importance-sampling correction then multiplied
each completion's loss by its own probability, so TRL's logged
`importance_sampling_ratio` averaged **2e-03** with a minimum of **0.0** where
on-policy sampling should give **1.0**. Short completions dominated the
gradient: the 4-token handoff marker carried most of it, not the 0.39% the
final4 token-counting analysis claimed. Fixed in 7c16c52, with a regression
test that fails on the parent commit.

Nothing in final2-final6 was produced under a correct gradient. This is the
first re-run.

## Runs

Two, sequential, from R-immediate, identical except lambda:

```
--lam {0.1, 1.0} --c-big 2210.64 --lr 2e-4 --beta 0.04 --eps-start 0
--micro-batch 1 --temperature 0.9 --max-completion-length 2048
--steps 25 --ckpt-every 25 --seed 50204   (loss_type unset -> dapo)
```

Same seed for both, so the pair differs only in lambda. Same collapse guard.

## Primary check: did the fix take?

**TRL's `sampling/importance_sampling_ratio/mean` should now sit near 1.0**
(and its min well above 0.0) in both runs, against 2e-03 across every earlier
phase. This is a property of the code, not of the data, so it is decisive on
the first few logged steps. If it does not, the fix did not work and nothing
else here should be read.

## Secondary: the lambda direction, and why one pair cannot settle it

With the gradient now correctly weighted, the per-question arithmetic should
finally express itself: `handoff - self = 0.196 - 0.726*lambda`, i.e. **+0.123
at lambda=0.1** (rate should rise) and **-0.530 at lambda=1.0** (rate should
fall).

**This pair is underpowered on purpose and I am saying so before running it.**
final6 measured single-run MATH DEV handoff rates of **0%, 14.9%, 26.0% and
33.6%** across four runs of one identical setting — a 33.6-point spread. A gap
between one run at each lambda cannot clear that. So:

- a gap **above 33.6 points in the predicted direction** would be genuinely
  suggestive;
- anything smaller, in either direction, is **inconclusive** and I will report
  it as such rather than as evidence about lambda;
- the honest version of this experiment is 3+ seeds per lambda, which this is
  not.

## Predictions, MATH DEV (1,000) at step 25

| run | handoff | accuracy | mean cost |
|---|---|---|---|
| lambda = 0.1 | **32%** | **70.0** | **1680** |
| lambda = 1.0 | **12%** | **65.5** | **1000** |

Predicted gap **20 points** in the right direction — which by my own criterion
above is **not enough to conclude anything**. I expect to end this phase saying
"direction consistent, magnitude inside the noise, needs seeds".

IS ratio mean: **0.9-1.0** in both runs. Clip rate 1-3%. Neither run tripping
the collapse guard.

## What would change my mind

- IS ratio still near 2e-03: the fix did not take; stop and re-diagnose.
- Gap above 33.6 points in the predicted direction: lambda does control the
  rate once the gradient is right, and the whole final2-final6 null was an
  artefact of this bug.
- Either run collapsing to 0% handoff: the instability survives the fix, and
  the marker-dominates-the-gradient story was not the cause of it either.
