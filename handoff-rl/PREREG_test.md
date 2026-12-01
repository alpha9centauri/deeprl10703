# Final TEST evaluation — pre-registration

Committed **before any TEST number is computed**. Time at writing:
**2026-11-25 04:45 PST**. TEST is read once for this claim.

## What is being tested

Two primary comparisons, each an RL checkpoint against **same-rate random
routing** on **MATH TEST accuracy**:

1. `final3-runA/ckpt-100` vs same-rate random at its own TEST handoff rate
2. `final3-runD/ckpt-25` vs same-rate random at its own TEST handoff rate

**Holm-corrected across the two.** Each is a paired bootstrap, B = 10,000, on the
accuracy difference; the two p-values (two-sided, from the bootstrap
distribution) are Holm-corrected at family-wise alpha = 0.05. Everything else in
this phase — GSM8K, R-immediate, Router 2, cost comparisons, per-level
breakdowns — is **secondary and not corrected**.

These two checkpoints were chosen because they were the best of twelve on MATH
**DEV**, which is exactly why they need a TEST read: the DEV estimates (+1.98
and +1.95 against random, CIs [-0.19, +4.17] and [-0.21, +4.12]) are
selection-inflated.

## Test sets, and a discrepancy in the brief

The brief says "the Week 5 TEST split (standard GSM8K test, 1,319, plus the MATH
4,500 test split)". Those are two different things and I am using the first:

| | brief says | what exists | using |
|---|---|---|---|
| GSM8K | "standard GSM8K test, 1,319" | Week 5 `gsm8k_test.jsonl` = **3,473** | **3,473** |
| MATH | 4,500 | Week 5 `math_test.jsonl` = **4,500** | 4,500 |

`data/splits_week5/PROVENANCE.txt` records that the canonical 1,319 GSM8K test
set "was retired as too small" and the Week 5 GSM8K test questions are drawn
from the GSM8K *train* pool instead, sharing no overlap with the Week 1 sets.
The canonical 1,319 set does exist with Week 1 baselines, but it is not "the
Week 5 TEST split", and MATH 4,500 only exists in Week 5. Both primary
comparisons are MATH-only, so this choice does not touch them.

**Contamination check, run before writing this file.** Week 5 TEST against
everything any system was trained on — Week 5 train, the GRPO prompt pool, and
the E1 warm-up subset — gives **0 shared ids and 0 shared question texts** on
both datasets. The GSM8K test questions come from the GSM8K train pool, so this
check was necessary rather than a formality.

## Protocol

Restart mode, greedy, 2,048-token cap, `generation_config="vllm"`, the same
`score_answer` as DEV. cost = small tokens x 1 + 7B tokens x 5.

**Reused rather than regenerated**, per the brief: the self-routing phase already
ran both references on these exact questions with the pinned settings
(verified in its logs: `temperature 0.0, max_tokens 2048, greedy = True,
generation_config pinned to vllm`):

- 1.5B alone: `results/scored/sr-refsmall-{gsm8k,math}.jsonl` (3,473 / 4,500)
- 7B alone: `results/scored/sr-refbig-{gsm8k,math}.jsonl` (3,473 / 4,500)

Regenerated: R-immediate, runA/ckpt-100 and runD/ckpt-25 on TEST in restart
mode, and a 1.5B pass carrying per-token log-probs for the Router 2 features on
both DEV and TEST.

## Router 2

Week 2's Router 2 is a supervised logistic regression on seven features of the
small model's own answer — `mean_logprob, min_logprob, boxed_mean_logprob,
gen_tokens, has_boxed, hit_cap, question_tokens` — and, as in Week 2, the
features are computed by **scoring the saved text**, so they describe exactly
the answer that was graded.

Week 2's version chose among five options {small, h25, h50, h75, big}. Restart
mode has a binary decision, so the adaptation, fixed here before fitting:

- fit on **DEV only** (the same 1,000 questions per dataset used throughout),
  target = the small model's correctness on that question;
- apply to TEST by ranking questions on predicted P(small wrong) and handing off
  the top r%, where **r is each RL checkpoint's realised TEST handoff rate**, so
  Router 2 and the checkpoint spend at the same rate;
- one Router 2 per dataset; no TEST data touches the fit, and no lambda or
  threshold is tuned on TEST.

## Predictions

### MATH TEST (4,500)

| system | handoff | accuracy | mean cost |
|---|---|---|---|
| 1.5B alone | 0% | **63.0** | **610** |
| 7B alone | 100% | **81.0** | **3120** |
| R-immediate | **12.5%** | **66.3** | **1040** |
| runA ckpt-100 | **28.5%** | **70.0** | **1550** |
| runD ckpt-25 | **29.0%** | **70.0** | **1630** |
| same-rate random @28.5% | 28.5% | **69.9** | **1525** |
| Router 2 @28.5% | 28.5% | **70.4** | **1530** |

### GSM8K TEST (3,473)

| system | handoff | accuracy | mean cost |
|---|---|---|---|
| 1.5B alone | 0% | **86.0** | **295** |
| 7B alone | 100% | **95.3** | **1450** |
| R-immediate | **2.8%** | **86.8** | **340** |
| runA ckpt-100 | **11.5%** | **87.8** | **470** |
| runD ckpt-25 | **0.5%** | **85.0** | **300** |

Rescue share on MATH TEST: **28-30%** for all three learned systems, as on DEV.
MATH by level: handoff rate rising monotonically with level for runA and runD,
reaching **~45% at level 5**; level 4 the most rescuable (~26%).

### The primary test

**Prediction: both comparisons FAIL after Holm correction.**

The reasoning matters more than the call. On DEV both checkpoints sat +1.95 to
+1.98 above same-rate random with CIs that just included zero at n = 1,000.
TEST has 4,500 MATH questions, so the standard error shrinks by about
sqrt(4.5) = 2.1x and the CI half-width falls from ~2.2 to ~1.0. **If the DEV
effect were real and unbiased, TEST would detect it**: +1.95 would come back as
roughly [+0.9, +3.0] and pass even after Holm.

But both checkpoints were selected as the best of twelve on DEV, so the DEV
estimate is inflated by the winner's curse. I predict the TEST point estimate
regresses to about **+0.8 to +1.2**, which at a half-width of ~1.0 and a Holm
threshold of alpha = 0.025 for the smaller p-value leaves both **just short of
significance**.

This is the first comparison in the whole project that is properly powered, so
"fails" here means something it did not mean on DEV: not "the test could not
tell", but "the effect, if any, is smaller than the selection estimate".

## What would change my mind

- Either checkpoint beating random with a Holm-corrected CI excluding zero:
  the handoff policy does something real, and the DEV nulls were underpowered
  rather than negative.
- Router 2 at matched rate beating both RL checkpoints: the learned policies are
  worse than a seven-feature logistic regression on the small model's own
  confidence, which would make the RL work hard to justify.
- TEST accuracies far from the DEV values for the fixed systems (1.5B, 7B,
  R-immediate): the two splits differ in difficulty and the DEV-to-TEST
  comparison needs rethinking before anything else is read.
