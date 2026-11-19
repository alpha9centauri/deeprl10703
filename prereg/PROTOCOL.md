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

## Run-to-run drift on the gateway, recorded 2026-11-18

Rule 7 required re-measuring generation noise on the new splits. Stage 1 supplied
an accidental replicate: the `gw3-initial` condition routed 100 of 100 questions to
the small worker and never switched, which makes it the same policy as the
standalone `small` condition, run separately against the same 100 ids.

At temperature 0.0 the two runs disagree on 4 of 100 answers on both datasets, and
on roughly half the token counts (53 of 100 on GSM8K, 45 on MATH). The paired
replicate difference is +0.0 [-4.0, +4.0] on each. Segment counts rule out a
chunking artifact: 1.72 against 1.69 segments per question on GSM8K and 3.03
against 2.96 on MATH, so the two runs chunk identically and the disagreement is
non-determinism in the worker pool.

That first replicate put the floor at ±4 points, far above the 1.60 and 0.08
measured on the frozen sets, which was already enough to make the conf3 margin
below fragile. So two deliberate replicates were run the same day, identical flags,
same 100 MATH ids (`tables/w5_s1c_replicate_drift.csv`):

| policy, run twice | accuracy | paired difference | answers flipped | cost |
|---|---|---|---|---|
| always-small | 58.0 to 63.0 | **+5.0 [+1.0, +10.0]** | 5 of 100 | 648 to 604 |
| confidence 3 | 63.0 to 61.0 | -2.0 [-6.0, +2.0] | 4 of 100 | 782 to 782 |

**The always-small replicate is a resolved difference between a policy and itself.**
Five flipped answers out of 100 was enough, because the paired bootstrap resamples
questions and the two runs agree on 95 of them, so the interval it reports is about
question sampling and says nothing about the stack. Cost moved 7% in the same pair.

This is stronger than a ±4 floor and it changes how every n = 100 result here is
read. At this n the paired bootstrap cannot tell a real routing gain from a rerun of
the same policy, so a resolved pair is necessary and not sufficient, and a margin
under about 10 points on MATH needs either replicates or a larger n before it is
reported as a finding. Rule 7 carries this. The honest summary of stage 1 is that it
sized the conditions, not that it separated them.

A degenerate replicate is still free and should be kept: whenever a routing
condition collapses to a single worker, pair it against that worker's standalone run
rather than discarding it.

## The budget curve, recorded 2026-11-18

The 2,048-unit cap inverted the worker ordering on MATH, which is a claim about one
budget. Sweeping 1,024 / 2,048 / 4,096 on both datasets turns it into a claim about
budgets, and the claim narrows: `tables/w5_s2_budget_curve.csv`.

| budget | MATH 1.5B / 3B / 7B | GSM8K 1.5B / 3B / 7B |
|---|---|---|
| 1,024 | 60.0 / 53.0 / 9.0 | 89.0 / 93.0 / 27.0 |
| 2,048 | 58.0 / 72.0 / 45.0 | 88.0 / 93.0 / 89.0 |
| 4,096 | 63.0 / 75.0 / 75.0 | 88.0 / 95.0 / 93.0 |

**The budget is a dial on one worker.** The 1.5B gains 3 points on MATH and loses 1 on
GSM8K across a fourfold range, because 1,024 tokens already covers its mean answer. The
7B gains 66 points on both. Only the most expensive worker is ever budget bound here, so
"the budget inverts the ordering" is better stated as "the budget removes the expensive
worker", and the inversion is what is left when it goes.

The cap does not fully lift at 4,096: the 7B reads 75.0 on MATH against its uncapped
84.0 on the same questions, because 4,096 units buys it only 819 tokens. The 1.5B and
3B are bound by the 2,048 token cap rather than the budget at that point, so their top
end saturates by construction and must not be read as a finding.

### The controller's edge is a window, not a trend

conf 3 against always-small, paired inside each budget
(`tables/w5_s2_gap_over_small.csv`):

| budget | MATH | GSM8K |
|---|---|---|
| 1,024 | +0.00 [-4.00, +4.00] | +0.00 [-4.00, +4.00] |
| 2,048 | +5.00 [+1.00, +10.00] | +2.00 [-2.00, +6.00] |
| 4,096 | +3.00 [-1.00, +8.00] | +1.00 [+0.00, +3.00] |

Non-monotone on both datasets, peaking at 2,048, as pre-registered. At 1,024 escalating
costs 2 units a token against a 1,024-unit allowance and is close to unaffordable; at
4,096 choosing an expensive worker up front beats routing to it late. **Routing under a
budget is useful in a window, and the window is where the cheap worker can finish and
the expensive one cannot.** The one resolved reading, +5.00 at 2,048, sits inside the
drift floor measured above and is not a finding on its own.

At 4,096 the blind control resolves against us a second time: Laya 3 on MATH reads
-5.55 [-9.83, -2.17] against its equal-cost blind reference
(`tables/w5_s2_b4096_equal_cost_reference.csv`). Two of the resolved equal-cost
comparisons across the whole experiment are controller losses and none is a win.

### What the pre-registration got right and wrong

`tables/predictions_vs_actual_w5s2.csv`, written by `scripts/score_stage2.py`. Mean
absolute error 2.81 points over 26 numeric predictions, and 5 of 9 claims held.

The drift predictions were almost exact (mean 2.5 predicted against 2.50, two of eight
resolved against two). The misses are worth keeping:

- **The cheap workers were underrated at low budget.** MATH 1.5B predicted 52, actual
  60.0; the 7B predicted 18, actual 9.0; GSM8K 7B predicted 48, actual 27.0. The
  expensive worker degrades faster under truncation than predicted and the cheap one
  does not degrade at all.
- **Always-3B is not unbeatable on MATH.** At 1,024 always-small reads 60.0 against its
  53.0. The best fixed policy depends on the budget.
- **Fixed conditions do not move more in cost than routed ones** (3.1% against 3.4%);
  they move more in accuracy.
- **GSM8K resolves pairs after all**, 7 of 20, every one of them against the 7B at
  1,024. Among the cheap workers and the controllers nothing resolves, which was the
  intent of the prediction but not what it said.

## The two gateway controllers, recorded 2026-11-18

Stage 1 of `PLAN_gateway_midway.md` ran eight conditions on the frozen 100 dev
questions per dataset: three standalone workers, three Laya-driven gateway modes
and two confidence-driven ones. Self route 2 is Varun's and is not here, and
Gateway 2 ran unrestricted because matching Varun needs his first-worker and
escalation rules, which the plan permits so the 2-versus-3 comparison changes only
the roster. All conditions completed with no fallbacks. Cost below is the budgeted
gateway accounting in rule 5, and never shares an axis with the unbudgeted
baselines.

### The budget inverts the worker ordering

`tables/w5_s1_budget_effect.csv` pairs each standalone condition against its
uncapped dev run on the same ids. The 2,048-unit cap allows the large worker at
most 409 tokens, and that binds: MATH large falls 84.0 to 45.0, a drop of 39.0
[-49.0, -29.0], with 64 of 100 questions stopped on the budget. GSM8K large falls
94.0 to 89.0 and MATH small 65.0 to 58.0, both real. GSM8K small reads 88.0 either
way, so forced-stay chunking costs nothing measurable on its own.

Under the cap the 7B is the *worst* single worker on MATH, 13 points below the 1.5B
[2, 24], and the 3B is the best single worker on both datasets. Every routing claim
here is therefore a claim about routing under a budget that penalises the large
worker. It is stated that way, and the uncapped column is reported beside it so a
reader can see which ordering they are looking at.

### Laya is near-degenerate and is not carried forward

Measured on 30 train questions per dataset before any GPU time was spent: the
controller picks `small` 30/30 on GSM8K in canonical option order but 26/30 with
the options reversed, and 29/30 against 25/30 on MATH. It is sensitive to option
ordering and insensitive to the question, which is not reading the state. Adding
the 3B as a third option made it more degenerate, not less. Inside the gateway it
does switch, 0.12 to 0.18 times per question, and buys nothing resolvable. Any
future off-the-shelf controller gets this permutation check before it gets a run.

### The confidence controller

Escalates one step up the cost order when the mean logprob of the segment just
emitted falls below a threshold. The threshold is a fit, so it is chosen on `train`
by Youden's J over 300 questions (`tune_confidence.py`): -0.0854 on GSM8K at AUC
0.759, -0.0727 on MATH at AUC 0.789. On GSM8K 117 of 300 train questions finish
inside their first segment and so can never be routed at all, against 26 on MATH,
which bounds what any checkpoint controller can do on GSM8K before it starts.

| condition | GSM8K acc / cost | MATH acc / cost | blind gap GSM8K / MATH |
|---|---|---|---|
| small | 88.0 / 309 | 58.0 / 648 | n/a |
| medium | 93.0 / 602 | **72.0** / 1075 | n/a |
| large | 89.0 / 1421 | 45.0 / 1861 | n/a |
| gateway 2, Laya | 88.0 / 470 | 62.0 / 775 | -2.75 / -0.18 |
| gateway 3, Laya | 87.0 / 297 | 60.0 / 661 | unavailable / +1.55 |
| confidence 2 | 90.0 / 389 | 61.0 / 986 | +0.64 / **-8.08** |
| confidence 3 | 90.0 / 316 | 63.0 / 782 | +1.88 / +0.61 |

On MATH the three-worker confidence controller beats always-small by 5.0 points
[1.0, 10.0], the first resolved routing gain in this project, and it is the only
condition with an equal-cost blind comparison available on both datasets that sits
above the control in both. Its lower bound sits exactly at the drift floor, so
under rule 7 it is reported with that caveat and is not settled by this run. GSM8K
resolves 0 of 28 pairs at n = 100; MATH resolves 15 of 28.

Two-worker confidence **loses** to the blind control by 8.08 [1.26, 17.58]. With
only the 1.5B and 7B on the roster, escalation has to jump to a worker that cannot
finish inside the cap, and it stops at the cap on 21 of 100 questions against 13
for the three-worker version. So the 3B earns its place as a survivable escalation
target rather than as a destination, which is a sharper answer to the plan's
value-of-3B question than the roster comparison alone gives.

Nothing yet beats always using the 3B, which the three-worker controller loses to
by 9.0 points [1.0, 17.0] while spending 27% less. Controller latency is not the
obstacle either way: the confidence rule costs microseconds at p95 against Laya's
0.28 to 1.11 s, and the chat's 20 ms hypothesis is comfortable for both.

### How much was available to win

`tables/w5_s1_routing_ceiling.csv`. Picking the cheapest worker that gets each
question right reaches 96.0 [92.0, 99.0] on GSM8K at an oracle cost of 334, and
79.0 [71.0, 87.0] on MATH at 732. The MATH figure is the striking one: a perfect
per-question chooser scores 16 points above the three-worker confidence controller
while spending slightly *less* than it does, so the headroom is real and is not
bought with budget.

The two datasets differ in how much of that is reachable. All three workers agree
on 82% of GSM8K questions and no worker answers 4%, leaving 14% where the choice
can matter at all. On MATH the unanimous share is 33% and 21% are answered by
nobody, leaving 46%. This is the cleaner explanation of why GSM8K resolves nothing
at n = 100: there is little there to resolve, and raising n is the wrong lever.

Measured as the share of the gap between always-small and the ceiling, the
three-worker controller captures 0.238 on MATH and 0.25 on GSM8K, and always-medium
captures 0.667 and 0.625. The best fixed policy captures more of the routing gap than
the router does, on both datasets. That is the bar, and it is the number the report
leads with rather than the margin over always-small.

### What the follow-up runs did to the headline

Three variants were run on the same 100 MATH questions, each changing one thing
against confidence 3 (`tables/w5_s1c_*`). The band and the opening worker come from
train as before.

| condition | accuracy | cost | de-escalations |
|---|---|---|---|
| confidence 3 | 63.0 | 782 | not available |
| with a return threshold | 63.0 | 770 | 15, against 87 already at the floor |
| opening at medium | 70.0 | 1203 | not available |
| both | 71.0 | 1095 | 56 |
| always-medium, for reference | 72.0 | 1075 | n/a |

Stepping down works as a cost lever and only there. On the variant that opens at
medium it fires 56 times and takes 108 units off the bill, 9%, for +1.0 point. On
the variant that opens at small it has nowhere to go: 87 of its decisions report no
floor and it saves 12 units. Nothing here is resolved against always-medium, and
the pair that comes closest, both changes together, lands at +1.0 [-6.0, +8.0]
against it while spending 2% more. Opening at medium buys medium's accuracy at
medium's price, which is what it should be expected to do.

Read with the replicate above, the stage 1 headline does not survive. The original
pair put confidence 3 five points above always-small; the replicate pair puts it two
points below, -2.0 [-7.0, +3.0]. Both intervals are consistent with no effect once
drift is admitted, so the correct statement is that no controller tried here is
separable from its own cheap worker at n = 100, and the gain reported this morning
was drift. That stands in the record rather than being replaced.

### A verdict bug, and the rule it changes

`gateway_compare.py` tested the blind gap one-sided, so `beats_blind_at_05` read
false both for a genuine tie and for a significant loss, and the printout called
both "not distinguishable". The two-worker loss above was being displayed as a tie.
The table now carries `loses_to_blind_at_05`, the printout separates the three
cases, and `tests/test_gateway_compare.py` holds a regression test. Rule 4 is a
floor, so a result below it has to be legible as a failure: every comparison helper
is checked against a known loss, not only a known win, before it is trusted.

A second one surfaced when the replicates arrived. The blind control is built from
whichever conditions report a fixed worker, collected into a dict keyed by that
worker, so passing two runs of always-small kept the last one silently and moved
every blind gap by the drift between them: confidence 3 read -3.39 against the
replicate baseline and +0.61 against the registered one. Duplicate standalone
workers are now refused with a message to pass one batch at a time, and that is
also the rule for reading these tables: a blind control belongs to one batch of
standalone runs and comparisons across batches are drift measurements, not
equal-cost comparisons.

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
   enough; the floor is what a coin flip buys at the same budget. It is reported
   against the ceiling too (`routing_ceiling.py`): the policy that picks the
   cheapest worker that gets each question right, which bounds every
   one-worker-per-question policy and makes a routing gain legible as a share of
   what was available rather than as a bare point difference. A checkpoint policy
   may exceed that ceiling, since switching mid-solution can assemble an answer no
   single worker produced, and that would be a finding rather than an error.
5. `c_b` is swept over {3, 5, 10} with 5 as the headline, and every table states
   its cost accounting — `week1_prefix` or `week2_full_small` for Weeks 1-4,
   `week5_unbudgeted_weighted_tokens` for the uncapped Week 5 baselines, and for
   anything run through the gateway `weighted emitted worker tokens; excludes
   controller, prefill, and loading`, which `run_gateway.py` writes into every
   manifest. Two accountings never share a table or a cost axis. The gateway
   tables are tagged `w5_s1_*` and `w5_s1b_*` to keep them apart from the
   unbudgeted `w5_*` ones.
6. Reading `test` more than once for the same claim, or selecting anything after
   seeing it, voids the number. If it happens, say so in the write-up rather than
   quietly re-running.
7. Run-to-run generation noise was 1.60 points on MATH-500 and 0.08 on GSM8K
   (`w2_run_noise.csv`). On the gateway stack it is far larger: always-small run
   twice on the same 100 MATH questions moved +5.0 [+1.0, +10.0], a resolved
   difference between a policy and itself, so the paired bootstrap at n = 100
   does not bound it. It resamples questions, not runs. A resolved pair is
   therefore necessary and not sufficient at this n, and no margin under about 10
   points on MATH is a finding until it is replicated or re-measured at a larger
   n. Every claim at n = 100 says so in those words. Replicating a condition
   costs one more run and is the cheapest way to earn the claim; see the drift
   section above.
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
