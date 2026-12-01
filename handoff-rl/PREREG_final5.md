# final5 — does lambda work once the handoff decision gets its share of the gradient?

Committed **before any final5 training run**. Time at writing:
**2026-11-26 07:00 PST**.

## Why

The final4 loss check found that every GRPO phase so far ran TRL 1.14.2's
default `loss_type='dapo'`:

```python
loss = (per_token_loss * mask).sum() / num_items_in_batch
```

a flat token-mean, so a sequence's weight is proportional to its length. The
`<HANDOFF>` marker is 4 tokens and every handoff is at-start, so on a measured
batch (final4 lambda=1.0 step 99) **all handoff sequences together carried
0.39% of the policy-gradient weight** against 99.6% on self-answer tokens.
Under `loss_type='grpo'`, which normalises per sequence, the same handoff
sequences would carry **26.56%** — a 68x difference from a default nobody set.

This phase runs the decisive contrast: the same two extreme lambdas, changing
only `loss_type`.

## The test, and why 10 points is the wrong bar

> Under `loss_type='grpo'`, lambda=1.0 should end with a clearly lower MATH DEV
> handoff rate than lambda=0.1, at both checkpoints.

The brief proposes "at least 10 points", citing the ~1.4-point run-to-run
spread from final4. **That 1.4 points is the spread in *excess over random*, not
in handoff rate.** The handoff-rate spread between two configuration-identical
runs (final3 runD and final4 lambda=0.3) is much larger:

| checkpoint | runD | final4 lam0.3 | gap |
|---|---|---|---|
| ckpt-25 | 29.9% | 13.2% | **16.7 points** |
| ckpt-50 | 13.7% | 7.2% | 6.5 points |
| ckpt-75 | 14.9% | 3.3% | 11.6 points |
| ckpt-100 | 14.8% | 15.4% | 0.6 points |

A 10-point bar would be cleared by noise alone at two of those four
checkpoints. So the pre-registered criterion is stricter:

**PASS requires, on MATH DEV, all three of:**
1. `handoff(lambda=1.0) < handoff(lambda=0.1)` at **both** checkpoint 25 and 50;
2. the gap **>= 20 points** at both checkpoints — above the 16.7-point maximum
   observed between identical configurations;
3. neither run collapsing (the usual guard: mean completion length < 50 tokens
   or rollout accuracy < 0.4 for 10 consecutive steps).

Requiring it at both checkpoints matters as much as the size: a single noisy
checkpoint produced the 16.7-point gap above, and a direction that holds twice
is much harder for noise to fake.

**Anything weaker is reported as a FAIL**, including a correctly-ordered gap of
10-20 points, which I would describe as "consistent with an effect but not
separable from the run-to-run spread this project has measured".

## Runs

Two, sequential, GPU 0 (GPU 1 is running another project's job). Identical to
final4 except `loss_type='grpo'`, set explicitly and logged:

```
--adapter runs/main1/final1-rimmediate/adapter  --c-big 2210.64
--lr 2e-4 --beta 0.04 --eps-start 0 --micro-batch 1
--temperature 0.9 --max-completion-length 2048
--steps 50 --ckpt-every 25 --loss-type grpo
lambda 0.1, then lambda 1.0
```

Per step this logs handoff rate, reward, `kl_to_start`, clip rate, and the
**first-token gradient share computed from the actual completion lengths**
under both aggregations — so final4's bounded estimate becomes an exact
measurement.

## Predictions, MATH DEV (1,000)

Start point R-immediate: 12.6% handoff, 66.80, cost 1047.7. 1.5B alone 63.40 /
608.5; 7B alone 81.70 / 3117.

With the decision now carrying ~26% of the gradient instead of ~0.4%, the
per-question arithmetic (`handoff - self = 0.196 - 0.726*lambda`) should finally
express itself: +0.123 at lambda=0.1, -0.530 at lambda=1.0.

| run | step | handoff | accuracy | mean cost |
|---|---|---|---|---|
| lambda = 0.1 | 25 | **40%** | **70.5** | **1610** |
| lambda = 0.1 | 50 | **50%** | **72.0** | **1860** |
| lambda = 1.0 | 25 | **6%** | **64.5** | **760** |
| lambda = 1.0 | 50 | **3%** | **63.9** | **685** |

Predicted gaps: **34 points at ckpt-25, 47 at ckpt-50** — both clearing the
20-point bar. **Predicted verdict: PASS.**

Also predicted: measured `first_token_share_grpo` of **5-10%** per step (the
final4 Jensen bound was >= 6.84%), against `first_token_share_dapo` of ~0.3%;
handoff weight share under grpo tracking the handoff rate itself; clip rate
staying at 1-3%; neither run collapsing.

## What would change my mind

- Gap under 20 points, or the wrong sign at either checkpoint: the aggregation
  default was not the explanation, and three phases of flat lambda response
  need a different one. This is the outcome that would most change the
  project's conclusion, because it closes off the last cheap explanation.
- lambda=0.1 collapsing toward 100% handoff, or lambda=1.0 toward 0% with
  accuracy below 1.5B-alone (63.40): the stronger decision gradient has made
  the policy degenerate rather than selective, and the gap would be real but
  uninteresting.
- Measured `first_token_share_grpo` near 0.3%: the loss-type change did not do
  what the source reading says it does, and the whole premise needs rechecking
  before the result is read.
