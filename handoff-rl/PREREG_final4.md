# final4 — clean lambda sweep with the truncation bug fixed

Committed **before any final4 training run**. Time at writing:
**2026-11-25 07:05 PST**. Step 1 is already done and its numbers below are
measurements, not predictions.

## Step 1 result: temperature 0.9, and what the probe actually showed

200 MATH prompts from the GRPO pool, 8 samples each, cap 2048, one engine,
sampling from R-immediate (`runs/main1/final4_probe.json`):

| temperature | self-answer clip rate | mixed groups | handoff rate | mean length |
|---|---|---|---|---|
| **0.9** | **2.4%** | **75.0%** | 23.9% | 416 |
| 0.7 | 2.3% | 63.0% | 21.6% | 423 |
| 0.6 | 2.2% | 60.0% | 19.4% | 442 |

By the pre-specified rule — highest temperature with clip <= 10% **and** mixed
>= 50% — the choice is **T = 0.9**. All three qualify on clip; 0.9 is also the
best on mixed groups, so the rule and the diversity criterion agree.

**But the probe did not find the problem it was designed to find, and that is
the important result.** final3 run D used exactly these settings — T = 0.9, cap
2048 — and ended with **33.4%** of self-answers clipped. At the *start point*
the same temperature clips 2.4%. So the clip problem is **not** a property of
the initial temperature: it develops during training as the policy drifts toward
longer outputs (final3 run A's clipped share rose 35.7% -> 46.6% over 200 steps).

Lowering the temperature cannot fix a drift that happens later, and it costs
exploration (mixed groups 75% -> 60%). So T = 0.9 is kept, and **the per-step
clip rate is the number to watch**. Pre-committing to the reading: if a run's
self-answer clip rate exceeds **20%** in its last 25 steps, I will report that
run as contaminated by the same artefact as final2/final3, not as a clean
lambda measurement.

## A duplicate: lambda = 0.3 is final3 run D

The requested lambda = 0.3 arm — restart mode, same pool, same precomputed 7B
answers, C_big 2,210.64, from R-immediate, lr 2e-4, beta 0.04, cap 2048,
epsilon 0, T 0.9, 100 steps, checkpoints every 25 — is **configuration-identical
to final3 run D**, same seed included. Earlier in final3 two separately launched
processes with matched settings produced bit-identical rollouts, so re-running
it would consume ~2.3 h of GPU to reproduce a known result.

**So final4 trains lambda = 0.1 and lambda = 1.0, and reuses run D as the
lambda = 0.3 arm.** Its four checkpoints are already DEV-evaluated. Flagged as a
deviation from "three runs"; say the word and I will run it for completeness.

Run D's checkpoints under the step-4 selection rule (measurements, not
predictions):

| checkpoint | handoff | MATH DEV acc | own same-rate random | excess |
|---|---|---|---|---|
| ckpt-25 | 29.90% | 70.80 | 68.87 | **+1.93** |
| ckpt-50 | 13.70% | 66.50 | 65.91 | +0.59 |
| ckpt-75 | 14.90% | 67.70 | 66.13 | +1.57 |
| ckpt-100 | 14.80% | 66.00 | 66.11 | -0.11 |

Selected for lambda = 0.3: **ckpt-25**.

## What a correct reward predicts lambda should do

With the cap at 2048 and clipping near 2%, the per-question arithmetic is
finally the one the design intended. Using the pool's MATH figures (7B accuracy
0.83 at ~440 tokens, 1.5B 0.634 at ~600 tokens, C_big 2,210.64):

```
handoff      R = 0.830 - lambda * 2204/2211 = 0.830 - 0.997*lambda
self-answer  R = 0.634 - lambda *  600/2211 = 0.634 - 0.271*lambda
difference (handoff - self) = 0.196 - 0.726*lambda
```

- **lambda = 0.1 -> +0.123**: handing off pays, the rate should **rise**
- **lambda = 0.3 -> -0.022**: nearly tied, the rate should stay near the start
- **lambda = 1.0 -> -0.530**: self-answering pays clearly, the rate should **fall**

That monotone response is what final2 failed to produce on a corrupted reward
and is the single clearest thing this sweep can show.

## Predictions, MATH DEV (1,000), at step 100

lambda = 0.3 is omitted: it is already measured above.

| run | handoff | accuracy | mean cost |
|---|---|---|---|
| lambda = 0.1 | **40%** | **72.5** | **1950** |
| lambda = 1.0 | **5%** | **64.5** | **740** |

Selected-checkpoint excess over its own same-rate random line: **+1.8** for
lambda = 0.1, **+0.8** for lambda = 1.0 (lambda = 0.3 is +1.93, known).

Per-step: kl_to_start median **0.001-0.01** (as run D, beta 0.04 holds it down);
clip rate rising from ~2% toward **10-25%** by step 100 in both runs, because
that drift is what the probe showed temperature cannot prevent.

Collapse guard: I predict **neither run trips it**. beta = 0.04 kept runs A and
D stable; only the beta = 0 runs collapsed.

## Step 4 selection rule (fixed here)

For each lambda, evaluate all checkpoints on the 1,000 MATH and GSM8K DEV
questions, and select the single checkpoint with the **highest MATH DEV accuracy
minus its own same-rate random line**. Ties, if exact, go to the earlier step.
That gives three selected checkpoints, one per lambda.

## Step 5 predictions, MATH TEST

Primary: the three selected checkpoints vs same-rate random on MATH TEST
accuracy, **Holm-corrected across the three** (family-wise alpha = 0.05, so the
smallest p must clear 0.0167).

The lambda = 0.3 arm's selected checkpoint is run D ckpt-25, which has already
been read on TEST in the last phase: **+1.51 [0.39, 2.61], p = 0.0064**. That is
a re-use of an existing TEST read, not a second read of the same claim, and it
is reported as such.

**Predicted: lambda = 0.3 passes, lambda = 0.1 passes, lambda = 1.0 fails.**
lambda = 1.0 should route so little that it cannot separate from random;
lambda = 0.1 should route a lot and, if the selection signal is real, convert
some of it. Under Holm the two survivors need p < 0.025 and p < 0.0167
respectively, which the DEV excesses above make plausible but not safe.

## What would change my mind

- The handoff rate **not** moving monotonically with lambda: with the reward
  finally uncorrupted, that would mean the cost term still is not reaching the
  decision, and final2's null would survive its own bug fix.
- Clip rate above 20% by step 100: the run is contaminated again and its lambda
  reading should not be trusted.
- lambda = 0.1 landing far above the random line: the headline would stop being
  "routing ties random" and the whole project's conclusion would need revisiting.

---

# Deviation and correction — 2026-11-25 09:45 PST, before the lambda=0.3 run

## The 33.4% figure for final3 run D was my error

The user directed me not to reuse run D because its self-answer clip rate was
33.4%, above this phase's 20% contamination threshold. **That number is wrong,
and it was wrong in the final3 NOTE too.** The correction, measured directly:

| run | cap | TRL `clipped_ratio` | handoff rate | difference | my derived figure | DIRECT measurement |
|---|---|---|---|---|---|---|
| final3 runA | 512 | 0.466 | 0.278 | **+0.188** | 64.6% | not instrumented |
| final3 runD | 2048 | 0.247 | 0.233 | **+0.014** | 32.2% | not instrumented |
| **final4 lam0.1** | 2048 | **0.243** | **0.233** | **+0.011** | **31.7%** | **1.4%** |

final4's lambda=0.1 run has essentially the same `clipped_ratio` and handoff
rate as run D, so the old derivation applied to it would report **31.7%** —
while the direct instrumentation added for final4 measures **1.4%**.

The cause: TRL's `completions/clipped_ratio` counts completions that do not end
in EOS, and **every handoff ends with the appended `<HANDOFF>` marker, not EOS**,
so each one is counted as clipped. At cap 2048 `clipped_ratio` is therefore
almost exactly the handoff rate (0.247 vs 0.233), and the ~1% residual is the
only real truncation. Dividing by `(1 - handoff rate)`, as final3's analysis
did, double-counts the handoffs and manufactures a 30%+ figure out of ~1%.

**So run D was not contaminated.** Corrected readings: run A at cap 512 really
did clip about **26%** of self-answers (0.188/0.722), so it was genuinely
affected, though by a quarter not two-thirds; run D at cap 2048 clipped about
**1.8%**. The claim in the final3 NOTE that "the 2048 fix is partial" is
withdrawn — the fix worked, and the evidence that it worked was misread.

## The deviation, which I am carrying out anyway

The stated reason for rejecting run D does not hold. The instruction still
does, on grounds that survive the correction: all three arms produced by the
same code path, with the same **directly measured** clip rate rather than two
different derivations, is cleaner than mixing a final3 artifact into a final4
sweep. It also gives a determinism check against run D, which should reproduce
closely.

**So: after lambda=1.0, a fresh lambda=0.3 is trained with settings identical to
the lambda=0.1 run** — T 0.9, cap 2048, lr 2e-4, beta 0.04, epsilon 0, 100
steps, checkpoints every 25, same collapse guard. All three final4 arms then go
through DEV selection and TEST. Run D stays in the tables as a labelled final3
reference only.

Prediction for the fresh lambda=0.3, stated before it runs: because it is
configuration-identical to run D, I expect it to **reproduce run D closely** —
MATH DEV ckpt-25 near 29.9% handoff and 70.8 accuracy, ckpt-100 near 14.8% and
66.0 — and to measure a **direct self-answer clip rate of 1-3%**, like
lambda=0.1. If it instead clips far more than lambda=0.1, then lambda really
does drive clipping and the correction above is incomplete.
