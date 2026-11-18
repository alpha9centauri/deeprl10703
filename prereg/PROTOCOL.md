# Experimental protocol

Fixed on 2026-11-16, before any model was run on the new splits. Everything from
Week 5 on follows this. Weeks 1–4 predate it and are described at the end.

MATH `train` and `dev` were re-drawn the same day, before any generation, to match
MATH `test`'s level and subject mix; the first draw took the train pool's own mix.
No other split changed. That window is now shut — once stage 1 runs, a re-draw
means discarding outputs, so these ids are final.

## The three splits

Built by `scripts/make_splits.py` into `data/splits/`, seed `10703`, recorded in
`data/splits/manifest.json` down to the individual question ids.

| Split | May be used for | Must never be used for |
|---|---|---|
| `train` | fitting anything — GRPO, router coefficients, policy learning | reporting a number |
| `dev` | every selection decision — thresholds, λ, operating points, hyperparameters, which score definition to keep | fitting parameters; reporting a headline number |
| `test` | final numbers, read once per claim | any selection or fitting, ever |

The separation of `train` from `dev` is the part that is easy to lose. Choosing an
operating point is fitting one parameter, so it belongs on `dev`; if it happens on
`train` it is fit on the same data as the model, and if it happens on `test` the
test number is no longer held out.

## Sizes, and why

From `tables/w4_power.csv`. Resolving a difference of δ at 80% power with a
two-sided 0.05 test on paired binary outcomes needs

    n >= (z_0.975 + z_0.80)^2 * p_d / δ^2 = 7.849 * p_d / δ^2

where `p_d` is the rate at which the two systems disagree. The comparisons this
project actually makes run `p_d` = 0.033 (GSM8K router vs big alone) to 0.074
(MATH ceiling vs big alone), so resolving 1 point needs ~2,600 to ~5,800
questions. The old sets hold 1,319 and 500, which is why almost nothing in
Weeks 1–4 was separable.

| Dataset | train | dev | test | test resolves 1 point up to |
|---|---|---|---|---|
| GSM8K | 2,500 | 1,500 | 3,473 | `p_d` ≤ 0.044 |
| MATH | 2,500 | 1,500 | 4,500 | `p_d` ≤ 0.057 |

GSM8K `test` covers every GSM8K comparison measured so far, including ceiling vs
big alone at 0.041. MATH `test` covers router vs big alone (0.054) but not ceiling
vs big alone (0.074), which needs ~5,800 and is not reachable from this pool; that
one comparison stays underpowered and must be reported as such.

`train` at 2,500 is ample: the Week 2b GRPO run used 512, and 500 steps at 4
prompts per step draws 2,000.

## Where the questions come from

- **GSM8K** — all three splits are drawn from the 7,473-question GSM8K *train*
  split. The canonical 1,319-question test split is too small for a powered claim
  and has been examined repeatedly across Weeks 1–4, so it is not reused as test
  here. GSM8K train and test are built the same way, so drawing test from the
  train pool should cost nothing, but that is an assumption, so it is measured
  rather than asserted — see the checks below and the pre-registered pool check.
  The canonical split also cannot serve as test for any routing claim: Week 2
  cross-fitted router thresholds on its two halves, so every one of its 1,319
  questions has already had a threshold fit using its outcome.
- **MATH** — `train` and `dev` are drawn from the 7,500-question MATH train split;
  3,500 questions are left unused as reserve. `test` is the 4,500 MATH *test*
  questions that are not in MATH-500. All 500 MATH-500 questions are in the MATH
  test split and none are in train, so this is verified disjoint, and MATH `test`
  is the genuine test distribution rather than a train-pool draw.

Gold answers for MATH come from the final `\boxed{}` of each solution, because the
`hendrycks_math` release ships no answer field. The extractor reproduces all 500 of
MATH-500's curated answers as exact strings; `make_splits.py` re-checks this on
every run and aborts if it stops holding.

## What was checked before trusting the splits

- **MATH gold extraction.** Reproduces all 500 MATH-500 curated answers exactly,
  after collapsing whitespace. One gold (`math-test-04134`) carried a newline
  inside `\text{}` and is normalised to `90\text{ square units}`.
- **Matrix and interval answers are scoreable.** 127 golds are `\begin{pmatrix}`
  matrices and 47 are interval unions, which MATH-500 happens to contain none of.
  `math-verify` round-trips them, so they are not silent zeroes; they were worth
  checking because 500 of them scored wrong by construction would move MATH
  accuracy by 1.5 points.
- **Answer-length distribution matches MATH-500.** Median 3 characters in every
  split, the same as MATH-500; only 0.36–0.87% of answers exceed MATH-500's
  longest (53 characters). MATH-500 holding no long answers is a 500-draw
  artifact, not a different distribution, so the new MATH `test` stays comparable.
- **The GSM8K train pool matches the canonical test split.** Six covariates,
  7,473 pool questions against 1,319 canonical, standardised difference in
  brackets: question words 45.09 vs 46.25 (0.07), numbers in the question 3.33 vs
  3.44 (0.07), solution steps 3.17 vs 3.25 (0.05), solution lines 3.58 vs 3.66
  (0.04), question characters 234.5 vs 239.9 (0.05), log10 gold answer 1.79 vs
  1.76 (-0.03). A two-sample KS test reaches p = 0.04 on question words and on
  numbers in the question, but at these sample sizes it resolves differences this
  small as a matter of course: every D is ≤ 0.042. The canonical split is a shade
  longer and more numeric; nothing in it is a different distribution.
- **Two questions have `level: "Level ?"`** in the source data. Neither appears in
  the MATH test pool, so the level-matched draw gives them no share and both stay
  in reserve.

## MATH train and dev are matched to test, not to their own pool

MATH `test` is the natural MATH test pool rather than a draw from train, and the
two pools differ: the train pool runs 30.7% Level 5 against test's 26.4%, and
carries more Geometry (11.6% vs 9.7%) and less Prealgebra (16.1% vs 17.5%).

Drawing `train` and `dev` at the train pool's own mix would mean selecting every
threshold on `dev` against a mix harder than the one it then faces on `test`. So
both are apportioned to **test's joint level x subject mix** instead, over all 35
cells, by largest remainder. Every cell has the headroom for it; the tightest is
Level 1 Geometry at 41 available against 32 needed.

| Split | Level 1 | Level 5 | Geometry | Prealgebra |
|---|---|---|---|---|
| train | 8.80% | 26.44% | 9.72% | 17.56% |
| dev | 8.73% | 26.47% | 9.73% | 17.53% |
| test | 8.76% | 26.44% | 9.73% | 17.53% |

The build script enforces this: no marginal of `train` or `dev` may sit more than
0.5 points from test's, and it aborts rather than warns. Measured, the largest
deviation is 0.05 points on level and 0.11 on subject.

This costs nothing. `train` and `dev` are ours to draw, matching them is free, and
3,496 train-pool questions are left in reserve. It also means `dev` and `test`
accuracies are directly comparable, so a gap between them is evidence about
overfitting rather than about the level mix. GSM8K carries no level or subject
metadata, so nothing analogous is possible there; both its splits are plain random
draws from one pool, which is why its `dev` and `test` match by construction.

## Guarantees the build script enforces

It fails rather than warns on any of these:

- no question text appears in two splits
- exact-duplicate question text is assigned as one unit, so a repeated question
  cannot straddle a fit
- all 512 Week 2b GRPO training questions land in `train`, so that run stays
  uncontaminated and its 68 → 69 eval movement remains interpretable
- no GSM8K split overlaps the canonical 1,319-question test set
- no MATH split overlaps MATH-500
- MATH `train`/`dev` sit within 0.5 points of MATH `test` on every level
  share and every subject share

## Frozen reference sets

`data/gsm8k_test.jsonl` (1,319) and `data/math500_test.jsonl` (500) are untouched
and keep their Week 1–4 results. They are the only sets comparable to published
numbers, so they stay the external anchor: a final result may be reported on them
*once*, alongside the powered number from the new `test` split, and never used to
choose between systems.

## What still has to be generated

The splits hold questions, not model outputs; nothing can be measured on them
until the models have been run. Staged so each stage unblocks something, with rough
token volumes from the Week 1 means and throughput assumed at ~3k tok/s for the
1.5B and ~1.5k tok/s for the 7B:

| Stage | What | Volume | Rough GPU time |
|---|---|---|---|
| 1 | small and big greedy on all six splits | ~15.0M output tokens | ~2 h |
| 2 | handoff cuts 25/50/75 plus log-prob features, `dev` and `test` only | ~15.6M | ~3 h |
| 3 | 4 samples per question for agreement, `dev` and `test` only | ~20.9M | ~2 h |

Stage 1 alone is enough for the small/big baselines and the random-routing line.
Stage 2 adds the handoff and routing baselines. Stage 3 is only needed if the
agreement direction is revisited. These are estimates, not measurements — the
first real run should be timed and these replaced.

## The GSM8K pool check, pre-registered

Drawing GSM8K `test` from the train pool is the one deviation in this protocol.
The covariate evidence above says the pools are interchangeable, but covariates
are not accuracy, so the claim gets tested on accuracy as soon as stage 1 lands.
Fixed now, before the numbers exist:

- **What is compared.** Small-alone and big-alone accuracy on the new GSM8K `test`
  (3,473) against the Week 1 numbers on the canonical 1,319 — 74.91% and 91.74%.
  Unpaired two-sample z, since the question sets are disjoint.
- **What it costs.** Nothing. The canonical numbers already exist and were never
  selected on; small-alone and big-alone are forward passes with no threshold, so
  reusing them here spends neither GPU time nor a test read.
- **What it can resolve.** SE of the difference is 1.40 points for small and 0.89
  for big, so the 95% bounds are ±2.75 and ±1.75. Run-to-run generation noise on
  GSM8K is 0.08 points and does not widen them.
- **The decision rule.** If both differences fall inside those bounds, the report
  states the deviation is bounded at ~2.8 points and GSM8K results stand as
  written. If either falls outside, the write-up reports GSM8K as a train-pool
  result and drops any claim that it carries over to the canonical split.
- **What this does not do.** It cannot prove the pools identical. It bounds the
  shift at the resolution available and pairs that bound with covariates an order
  of magnitude smaller than the bound, which is as far as the data goes.

### Outcome, recorded 2026-11-18

The check was run early, on `dev` rather than `test`, because the dev generations
existed first and `dev` is drawn from the same train pool. Both differences fall
**outside** the bounds: small +11.42 against a bound of 2.91, large +3.79 against
1.82. `tables/w5_pool_check.csv`.

Two things had changed at once, so the gap was split (`scripts/stack_and_pool.py`,
`tables/w5_stack_vs_pool.csv`). Re-running the Week 1 question sets on the current
stack scores 74.00 on GSM8K against Week 1's 74.91, and 57.20 on MATH-500 against
54.80. Paired on the same questions, both stack effects sit inside their intervals,
so the generation stack is not the cause and the Week 1-4 frozen numbers stand. The
remainder is the pool: +12.34 on GSM8K and +6.13 on MATH-500, both real.

The decision rule therefore binds. GSM8K is reported as a train-pool result and no
claim carries over to the canonical split. Two consequences the rule did not
anticipate:

- The same applies to MATH `train` and `dev`, which are also train-pool draws.
- MATH `dev` and `test` come from *different* pools, so unlike GSM8K the dev-to-test
  transfer is not within-pool. The level and subject matching in this protocol
  equalises the marginals but demonstrably not the difficulty: MATH-500 and the new
  MATH `dev` have nearly identical level shares and still differ by about 6 points.
  Expect `test` to read roughly 6 points below `dev`, and treat any operating point
  selected on `dev` as needing that shift checked rather than assumed.

## Reporting rules

1. Every accuracy carries a 95% paired bootstrap interval (`bootstrap_ci.py`).
   A bare point estimate is not a result.
2. Comparisons are paired and within a single split. Never compare a number from
   one split against a number from another.
3. A difference the split cannot resolve is reported as unresolved, with the
   interval, not as a win. "Router 2 beats big alone by 0.5" is not a finding at
   any n this project will ever have.
4. Every routing system is also reported against the blind random-routing line at
   equal cost (`random_routing.py`). Beating small-alone and big-alone is not
   enough; the floor is what a coin flip buys at the same budget.
5. `c_b` is swept over {3, 5, 10} with 5 as the headline, and every table states
   its cost accounting — `week1_prefix` or `week2_full_small`.
6. Reading `test` more than once for the same claim, or selecting anything after
   seeing it, voids the number. If it happens, say so in the write-up rather than
   quietly re-running.
7. Run-to-run generation noise was 1.60 points on MATH-500 and 0.08 on GSM8K
   (`w2_run_noise.csv`). It must be re-measured on the new splits before any
   sub-2-point claim on MATH.
8. Every GSM8K result carries the pool check's outcome, stated once, so a reader
   knows the test questions came from the train pool and knows what that was
   measured to cost.

## What this supersedes

Weeks 1–4 had no dev set. Router thresholds were cross-fitted on two halves of the
test split: a rule tuned on half A was applied only to half B, so no question was
judged by a rule that had seen it. That is sound as far as it goes and those
results stand, but it leaves nothing held out, and it cannot support a trained
decision model. From Week 5 on, selection happens on `dev` and cross-fitting is
retired.

Existing results are not re-labelled. They are measured on the frozen sets, under
cross-fitting, and are reported that way.
