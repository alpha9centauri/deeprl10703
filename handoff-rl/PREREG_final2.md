# Final phase part 2 — GRPO in restart mode, lambda sweep

Committed **before any training run**. Time at writing: **2026-11-24 08:55 PST**.
Step 1 (the pool and the 7B precompute) is already done and its numbers are below;
they are measurements, not predictions.

## Setup, and one forced deviation

Start point: `runs/main1/final1-rimmediate/adapter` (R-immediate; MATH DEV 66.80%
at 12.6% handoff, cost 1,047.7).

**The prompt pool is 1,000, not the 4,000 requested.** Each Week 5 TRAIN split is
2,500 and the E1 warm-up subset consumed 2,000 of each, leaving 500 MATH + 500
GSM8K. I use all of them rather than reusing warm-up questions. The 75/25 MATH
sampling mix is still honoured by weighted sampling with replacement, so each MATH
question is drawn about 4.8 times across 400 steps. Agreed with the user before
training.

Measured on the pool: **7B accuracy 89.80%** (MATH 83.00%, GSM8K 96.60%),
**C_big = 2,210.64**. By MATH level the 7B scores 100 / 97.75 / 88.89 / 81.98 /
62.12 at mean costs 1,710 / 2,218 / 2,648 / 3,175 / 4,079.

`C_big` is a pool-wide mean over a 50/50 mix while training samples 75/25 MATH, so
the normaliser sits slightly below the cost the policy actually meets. Kept as
specified; it scales lambda by a constant.

## Why this experiment can work where main1's GRPO did not

In main1 the 7B *continued* from the prefix, so a handoff's value was confounded
with the prefix quality. In restart mode the reward cleanly separates the two
cases a handoff can fall into:

- **rescuable** (small wrong, 7B right): reward about `1 - lambda*cost/C_big`
- **unrescuable** (7B also wrong): reward about `0 - lambda*cost/C_big`

That is a direct gradient toward the distinction final1's labels could not
express. The arithmetic also says what lambda should do, using MATH level costs
against a ~600-token small answer:

| | gain from handing off | lambda=0.1 penalty | lambda=0.3 penalty |
|---|---|---|---|
| Level 4 | 0.82 − 0.62 = **0.20** | 0.117 | **0.350** |
| Level 5 | 0.62 − 0.37 = **0.25** | 0.157 | **0.472** |

So **lambda=0.1 should *increase* handoffs, including at level 5**, because the
1.5B is so weak there that routing still pays. **lambda=0.3 should suppress them,
and suppress level 5 harder than level 4** since its cost penalty is larger. This
is the opposite of the naive hope that a cost penalty cleans up level 5 first —
only a lambda large enough to make the L5 trade negative does that.

## Predictions at the final (step 400) checkpoint, MATH DEV

| lambda | Handoff | Accuracy | Mean cost | Rescue share |
|---|---|---|---|---|
| 0.1 | **17%** | **68.0** | 1,250 | 38% |
| 0.3 | **8%** | **65.5** | 800 | 40% |
| 1.0 (if run) | 1.5% | 63.8 | 640 | 35% |

Reference points: R-immediate 12.6% / 66.80 / 1,047.7; 1.5B alone 63.40 / 608.5;
same-rate random at 17% would be about 66.5 at cost 1,138.

### Level-4 vs level-5 handoff rates (R-immediate: L4 15.06%, L5 20.86%)

| lambda | L4 | L5 | direction |
|---|---|---|---|
| 0.1 | 18% | **24%** | both rise, L5 more |
| 0.3 | 9% | **8%** | both fall, L5 more — the ordering flips |

The L4/L5 flip at lambda=0.3 is the sharpest prediction here. If it does not
happen, the cost term is not reaching the level structure at all.

## Success test

> On MATH DEV, a checkpoint beats same-rate random routing in accuracy at equal or
> lower cost with the CI excluding zero, **OR** matches R-immediate's accuracy at
> lower cost with the cost CI excluding zero.

**Predicted: lambda=0.3 PASSES the second clause, narrowly; lambda=0.1 FAILS
both.** lambda=0.1 should gain accuracy but pay for it (+112 cost against random),
failing the first clause's cost condition. lambda=0.3 should cut cost
substantially with the CI clearly excluding zero; whether its accuracy still
"matches" R-immediate is the coin-flip, and I predict 65.5 against 66.80, which on
a 1,000-question paired test may or may not read as a match.

I am least confident about the rescue share. Every time I have predicted how well
the 7B does on a selected subset I have been too optimistic — 62% predicted
against 29.4% actual in final1. I am predicting only a modest 29.4% -> 38% here
for that reason.

## What would make me doubt the result

- Handoff rate collapsing to ~0 at lambda=0.1: the cost term would be dominating
  at a lambda where the arithmetic says it should not.
- Reward rising while DEV accuracy falls: the policy is farming the cost term,
  most likely by refusing to hand off and also truncating its own answers.
- The forced share not reaching 0 by step 100.
- Rescue share unchanged from R-immediate's 29.4%: GRPO would have moved the rate
  but not the targeting, which is the same outcome as main1's E3.

## Amendment — 2026-11-24 10:20 PST (written before any checkpoint was evaluated)

Three decisions that the plan above did not fix, recorded now so they are not
chosen after seeing results.

1. **Scheduling of lambda=1.0.** The brief says to run it "if both finish with
   time to spare". Both lambda runs occupy one GPU each until about 13:30 PST and
   a third 400-step run needs ~3h20m, which does not fit after the evaluations if
   run strictly afterwards. So lambda=1.0 starts on GPU 0 the moment the first two
   exit, while every checkpoint evaluation runs on GPU 1 alongside it. If
   lambda=1.0 does not reach step 400 by the deadline, the last checkpoint it
   produced is evaluated and reported as such, and the lambda=0.1/0.3 results
   stand on their own.

2. **Analysis seed and bootstrap pairing.** `final2_analyze.py` uses seed
   20261125, B=10,000 paired-bootstrap resamples and 1,000 empirical random-routing
   draws, matching final1. The bootstrap resample indices are drawn once per
   dataset and shared across every checkpoint and comparator, so a difference
   between two checkpoints cannot come from them being resampled differently.

3. **Scope of the success test.** It is applied to every checkpoint, not only
   step 400, and a lambda is reported as PASS if any of its checkpoints passes.
   The per-checkpoint verdicts are all reported, so the multiplicity is visible:
   with four checkpoints per lambda, a single PASS at one step and FAIL at the
   other three is weak evidence and will be described that way.
