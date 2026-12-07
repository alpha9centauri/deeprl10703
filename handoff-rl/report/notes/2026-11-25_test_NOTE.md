# Final TEST evaluation — handoff-rl

Written 2026-11-25 06:40 PST. TEST read once, under PREREG_test.md (committed
94048bc, before any TEST number was computed).

## Headline

**Both pre-registered primary comparisons pass.** On MATH TEST (4,500 held-out
questions), both RL checkpoints beat same-rate random routing on accuracy,
significant after Holm correction across the two:

| comparison (MATH TEST) | d accuracy | 95% CI | p raw | **p Holm** | sig. |
|---|---|---|---|---|---|
| runA ckpt100 vs same-rate random (29.4%) | **+1.50** | [0.34, 2.62] | 0.0092 | **0.0128** | **yes** |
| runD ckpt25 vs same-rate random (27.6%) | **+1.51** | [0.39, 2.61] | 0.0064 | **0.0128** | **yes** |

This is the first positive result in the project, and it is the right kind:
a confirmatory read on a held-out split, of two checkpoints selected earlier on
DEV, with the test and the correction fixed in advance.

**I predicted both would fail.** I argued the DEV estimates (+1.98, +1.95) were
inflated by picking the best of twelve and would regress to +0.8-1.2, landing
just short. They regressed only to +1.50 and the larger test set resolved them.
The prediction was wrong in the direction of under-claiming.

**The cost story is what makes runA interesting.** Against same-rate random:

- runA ckpt100: accuracy **+1.50**, cost **+37.7 [-7.1, +83.2]** — the cost CI
  includes zero, so the accuracy is bought for no reliable extra spend.
- runD ckpt25: accuracy +1.51, cost **+118.8 [73.8, 165.3]** — it pays.

## The large caveat: Router 2 does better at the same handoff rate

| MATH TEST | handoff | accuracy | cost |
|---|---|---|---|
| 1.5B alone | 0% | 55.13 | 619 |
| R-immediate | 11.8% | 58.04 | 1041 |
| **runA ckpt100** | 29.4% | **62.67** | **1577** |
| **runD ckpt25** | 27.6% | **62.31** | **1602** |
| Router 2 @29.4% (rate-matched) | 29.4% | **64.87** | 1921 |
| Router 2 @27.6% (rate-matched) | 27.6% | 64.36 | 1845 |
| 7B alone | 100% | 75.69 | 3134 |

Rate-matched, Router 2 beats the RL checkpoints by about two points, both
significant: runA **-2.20 [-3.44, -0.98]** p = 0.0006, runD **-2.04
[-3.27, -0.87]** p = 0.0012. That fired a pre-registered doubt condition, so it
is reported as the headline's main qualification rather than a footnote.

**But matched rate is not matched cost, and the gap is entirely the cost.**
Router 2 decides *after* generating the small model's full answer and reading its
log-probs, so it always pays for that answer, and the questions it picks have
longer 7B solutions. At 29.4% it spends 1,921 against runA's 1,577 — 22% more.
Re-run at the rate that matches each checkpoint's **cost**:

| MATH TEST, cost-matched | d accuracy (RL − Router 2) | 95% CI | p |
|---|---|---|---|
| runA ckpt100 | **+0.47** | [-0.80, +1.73] | 0.48 |
| runD ckpt25 | -0.04 | [-1.27, +1.16] | 0.96 |
| R-immediate | -0.16 | [-1.38, +1.07] | 0.80 |

**At equal spend they are indistinguishable.** Router 2's advantage is bought,
not earned. It is also a strictly easier problem: Router 2 sees the small
model's finished answer and its confidence (DEV AUC 0.897 on MATH), while the RL
policy decides from the question alone and hands off before generating anything,
which is why its handoffs cost ~4 tokens instead of a full answer.

Both beat random at their own rate — Router 2 by **+3.70 [2.93, 4.47]** at
29.4%, at +382 cost. So the honest summary is: *two different ways of spending
more to get more, with no reliable difference between them per unit of spend, and
the RL policy the cheaper of the two to operate.*

## MATH TEST is harder than MATH DEV — a doubt condition that fired

| | DEV (1,000) | TEST (4,500) |
|---|---|---|
| 1.5B alone, MATH | 63.40 | **55.13** |
| 7B alone, MATH | 81.70 | **75.69** |
| 1.5B alone, GSM8K | 86.20 | 85.83 |
| 7B alone, GSM8K | 95.50 | 95.08 |

GSM8K is unchanged; MATH drops 6-8 points for every system. Not the level mix
(L1 9.1% vs 8.8%, L5 27.8% vs 26.4%) nor subject mix (within 1-2 points): the
1.5B is worse *within* every level, by 8 points at L2/L3 and **11 points at L4
and L5**. The DEV sample was an easier draw.

Every absolute MATH prediction below is therefore ~8 points too high. The
primary comparison is unaffected: it is internally referenced, with the random
line built from the same TEST 1.5B and 7B outputs, so it moves down with
everything else. One consequence worth noting — the 7B's edge over the 1.5B is
*larger* on TEST (20.6 points vs 18.3), so this is a more favourable setting for
routing, not a less favourable one.

## GSM8K TEST (3,473), secondary

| system | handoff | accuracy | cost |
|---|---|---|---|
| 1.5B alone | 0% | 85.83 | 299 |
| R-immediate | 2.4% | 85.95 | 339 |
| runA ckpt100 | 14.2% | 88.40 | 504 |
| **runD ckpt25** | **0.03%** | **85.11** | 302 |
| Router 2 @14.2% | 14.2% | 90.47 | 549 |
| 7B alone | 100% | 95.08 | 1446 |

**runD ckpt25 hands off essentially never on GSM8K** (1 question in 3,473) and
ends up 0.7 points *below* the 1.5B alone. Whatever it learned is MATH-specific
and does not transfer; runA at least routes on both.

## MATH TEST by level

| level | n | 1.5B | 7B | rescuable | runA handoff | runA acc | runD handoff | runD acc |
|---|---|---|---|---|---|---|---|---|
| 1 | 394 | 87.82 | 93.15 | 7.11% | 9.14% | 89.34 | 6.35% | 87.31 |
| 2 | 804 | 73.26 | 89.05 | 17.54% | 17.66% | 78.48 | 11.69% | 76.99 |
| 3 | 1026 | 65.79 | 83.43 | 20.57% | 22.61% | 71.83 | 19.88% | 70.47 |
| 4 | 1086 | 50.92 | 74.86 | 26.80% | 33.98% | 59.30 | 33.43% | 60.59 |
| 5 | 1190 | 26.72 | 54.96 | 31.18% | 45.55% | 38.32 | 46.55% | 38.66 |

Handoff rate rises monotonically with level for both, reaching ~46% at level 5,
and tracks the rescuable fraction (7.1% -> 31.2%). The targeting is real and in
the right direction — which is consistent with both beating random.

Rescue share of handoffs, MATH TEST: R-immediate 27.4%, runA 30.5%, runD 28.6%.

## Predictions vs actual

| | predicted | actual |
|---|---|---|
| 1.5B alone MATH | 63.0 | **55.13** |
| 7B alone MATH | 81.0 | **75.69** |
| R-immediate MATH | 12.5% / 66.3 / 1040 | 11.8% / **58.04** / 1041 |
| runA ckpt100 MATH | 28.5% / 70.0 / 1550 | **29.4%** / **62.67** / **1577** |
| runD ckpt25 MATH | 29.0% / 70.0 / 1630 | **27.6%** / 62.31 / **1602** |
| runD ckpt25 GSM8K | 0.5% / 85.0 / 300 | **0.03%** / 85.11 / **302** |
| rescue share MATH | 28-30% | **27.4-30.5%** |
| L5 handoff rate | ~45% | **45.6 / 46.6%** |
| **primary test** | **both FAIL after Holm** | **both PASS** |

Handoff rates, costs, rescue shares and the level profile were all close.
Every MATH accuracy was ~8 points high, for the split-difficulty reason above.
The call that mattered — the primary test — was wrong.

## Protocol notes

- **GSM8K count.** The brief said "standard GSM8K test, 1,319"; the Week 5 TEST
  split's GSM8K half is **3,473**, drawn from the GSM8K train pool, with
  PROVENANCE recording that the canonical 1,319 set "was retired as too small".
  Used 3,473. Both primary comparisons are MATH-only, so this does not touch
  them.
- **Contamination.** Week 5 TEST against Week 5 train, the GRPO prompt pool and
  the E1 warm-up subset: **0 shared ids, 0 shared question texts** on both
  datasets. Necessary to check, since the GSM8K test questions come from the
  train pool.
- **Reuse.** 1.5B alone and 7B alone are the self-routing phase's
  `sr-refsmall-*` / `sr-refbig-*` on these exact questions, verified generated
  at the pinned settings (temperature 0.0, max_tokens 2048, greedy,
  generation_config pinned to vllm). About 16,000 generations not repeated.
- **Router 2 features** are computed by scoring the saved 1.5B text rather than
  regenerating it, as Week 2 did, so the features describe exactly the answer
  being graded. DEV has no saved text, so it is generated with log-probs in one
  pass and fitted on its own score. No TEST data touches the fit.
- Restart mode, greedy, 2,048 cap, `score_answer` as on DEV throughout.

## Cost

**39 minutes** of GPU wall across 7 wrapper runs, GPU 0 only. Three TEST
evaluations 8m28s / 7m07s / 7m05s; four feature jobs 1m37s to 9m22s.

## Files

```
tables/test_primary.csv         the two primary comparisons, Holm-corrected
tables/test_main.csv            every system, both datasets
tables/test_paired.csv          all paired bootstraps incl. cost-matched Router 2
tables/test_random.csv          same-rate random, 1,000 empirical draws
tables/test_router2.csv         Router 2, rate-matched and cost-matched
tables/test_math_by_level.csv   MATH TEST levels 1-5
plots/test_math.png             MATH TEST cost vs accuracy with the random line
eval/test_*.jsonl               per-question predictions for every system
PREREG_test.md                  predictions and the fixed test, committed first
```

## What this does and does not establish

It establishes that a GRPO-trained handoff policy can beat random routing at the
same rate on a held-out set, by about 1.5 points, essentially free for runA.

It does not establish that the RL is worth it. A seven-feature logistic
regression on the small model's own confidence reaches the same accuracy per
unit of cost, and does so without any RL. The case for the learned policy is
that it decides *before* generating, so its handoffs are cheap — which is an
argument about where the decision sits in the pipeline, not about GRPO.

---

# Follow-up — secondary and exploratory

Added 2026-11-25 06:55 PST. **None of this section is pre-registered.** It is
exploratory analysis of the existing MATH TEST outputs, CPU only, no new
generations. The cost-matched Router 2 comparison earlier in this note is
also secondary and exploratory and should be read under the same heading.

The primary result of record remains the two Holm-corrected comparisons in
PREREG_test.md. The bootstrap below draws its own resample indices, so the same
quantities differ from the primary table in the third decimal (runA vs random:
+1.498 primary, +1.503 here); the pre-registered numbers are the ones to cite.

## 1. The warm-up alone does not beat random

| MATH TEST, vs its OWN same-rate random | rate | Δ accuracy | 95% CI | p | Δ cost |
|---|---|---|---|---|---|
| **R-immediate** | 11.8% | **+0.48** | **[-0.66, +1.60]** | **0.40** | +51 [14, 89] |
| runA ckpt100 | 29.4% | +1.50 | [0.40, 2.59] | 0.0070 | +38 [-6, 83] |
| runD ckpt25 | 27.6% | +1.51 | [0.43, 2.59] | 0.0076 | +119 [73, 166] |

R-immediate — the supervised warm-up, before any GRPO — is **not**
distinguishable from routing at random at its own rate, and it still pays 51
units more than random for the privilege. Both GRPO checkpoints are.

## 2. Did GRPO add anything beyond the warm-up?

**Directly**, each checkpoint clearly beats R-immediate — but it also spends
roughly 540 units more, so this comparison mostly measures buying more 7B:

| vs R-immediate (direct) | Δ accuracy | 95% CI | p | Δ cost |
|---|---|---|---|---|
| runA ckpt100 | +4.63 | [3.53, 5.73] | 0.0001 | +536 [496, 577] |
| runD ckpt25 | +4.27 | [3.18, 5.36] | 0.0001 | +561 [517, 605] |

**The question that controls for spend** is a difference-in-differences: each
system's excess over its *own* same-rate random line, differenced. That asks
whether GRPO improved the *routing*, rather than moving further along the random
line:

| excess-over-random, minus R-immediate's | Δ | 95% CI | p |
|---|---|---|---|
| runA ckpt100 | **+1.03** | **[-0.06, +2.09]** | **0.064** |
| runD ckpt25 | **+1.04** | **[-0.01, +2.10]** | **0.052** |

**Both just miss significance at 0.05.** So the honest reading is: GRPO's
checkpoints clear the random line where the warm-up does not, but the ~1-point
improvement in routing quality *over the warm-up* is suggestive rather than
established. On this evidence the attribution of the primary result
specifically to GRPO, as opposed to the warm-up plus a higher operating rate,
is weaker than the primary comparison alone would suggest.

For completeness, the literal reading of "versus R-immediate's own random line"
— each checkpoint against random at **11.8%**, R-immediate's rate — is in
`tables/test_followup.csv`: +5.11 and +4.75, both p = 0.0001. It is **not
cost-matched** (the checkpoints run at 27-29% and spend ~590 more), so it should
not be read as a routing comparison.

## Secondary/exploratory items in this note

- the cost-matched Router 2 comparison (RL vs Router 2 at equal spend)
- everything in this follow-up section
- GSM8K TEST results, the MATH-by-level table, and rescue shares

`tables/test_followup.csv` carries a `status` column marking every row.
