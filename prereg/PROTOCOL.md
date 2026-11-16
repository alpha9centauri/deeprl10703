# Experimental protocol

Fixed on 2026-11-16, before any model was run on the new splits. Everything from
Week 5 on follows this. Weeks 1–4 predate it and are described at the end.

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
| MATH | 2,501 | 1,500 | 4,500 | `p_d` ≤ 0.057 |

MATH train is 2,501 rather than 2,500 because each level's share is rounded
independently; nothing depends on the exact figure.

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
  train pool costs nothing, but it is a deviation worth stating plainly.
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
- **One question has `level: "Level ?"`** in the source data. It sits in MATH
  train and is left alone.

## A difference between dev and test worth remembering

MATH `train` and `dev` are stratified on level and match each other closely, but
`test` is the natural MATH test pool rather than a draw from train, and its level
mix differs:

| Split | Level 1 | Level 5 |
|---|---|---|
| train | 7.5% | 30.7% |
| dev | 7.5% | 30.7% |
| test | 8.8% | 26.4% |

So `dev` is slightly harder than `test`. This is inherent to how MATH's own
train and test splits were built, not an artefact of this draw, but it means a
threshold selected on `dev` is selected against a marginally harder mix than it
will face. Expect `test` accuracy a little above `dev` for that reason alone, and
do not read the difference as overfitting. GSM8K carries no level metadata, so
nothing analogous applies there.

## Guarantees the build script enforces

It fails rather than warns on any of these:

- no question text appears in two splits
- exact-duplicate question text is assigned as one unit, so a repeated question
  cannot straddle a fit
- all 512 Week 2b GRPO training questions land in `train`, so that run stays
  uncontaminated and its 68 → 69 eval movement remains interpretable
- no GSM8K split overlaps the canonical 1,319-question test set
- no MATH split overlaps MATH-500
- MATH `train`/`dev` preserve the level mix, stratified on `level`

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

## What this supersedes

Weeks 1–4 had no dev set. Router thresholds were cross-fitted on two halves of the
test split: a rule tuned on half A was applied only to half B, so no question was
judged by a rule that had seen it. That is sound as far as it goes and those
results stand, but it leaves nothing held out, and it cannot support a trained
decision model. From Week 5 on, selection happens on `dev` and cross-fitting is
retired.

Existing results are not re-labelled. They are measured on the frozen sets, under
cross-fitting, and are reported that way.
