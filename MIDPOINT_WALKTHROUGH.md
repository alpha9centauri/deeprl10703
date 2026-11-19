# Where the project stands, and how the pieces connect

Written 2026-11-18, for the midpoint. This is the narrative version: what we asked,
what we ran, what came back, and what we can honestly claim. Every number here is
in a table under `tables/`, named at the end of each section. `README.md` is the
reference record and `prereg/PROTOCOL.md` is the rulebook; neither is a story, which
is what this file is for.

---

## 1. The question, and what "cheaper" means

**Can a cheap model plus a decision rule match an expensive model for less
compute?**

Everything is a variation on that. The reason it is not obvious is that a small
model is not uniformly worse. On most questions it gets the same answer as the big
model for a fraction of the tokens. If we could tell which questions those are, we
could spend the big model only where it is needed.

So the project is not really about math. It is about **knowing when the cheap model
is about to be wrong.** Every experiment below is an attempt to find a signal that
says so, cheaply enough to be worth acting on.

**The cost rule.** Cost is never wall-clock time, which depends on the GPU we
happened to get. It is weighted output tokens: a token from the 1.5B costs 1 unit,
the 3B 2 units, the 7B 5 units. So "cheaper" always means fewer weighted tokens.

**Two cost accountings coexist and must never share a table.** This confuses
everyone, including us, so it is worth stating plainly:

| Accounting | Used by | What it counts |
|---|---|---|
| unbudgeted | Weeks 1 to 4, and `week5_baselines.py` | weighted tokens, with no cap, question answered to completion |
| budgeted gateway | every gateway run | weighted emitted worker tokens under a 2,048-unit cap, excluding controller, prefill and loading |

The same model has a different accuracy under each, because under the second one it
can be cut off mid-answer. Tables tagged `w5_s1*` are budgeted; everything else is
not. PROTOCOL.md rule 5 requires every table to name which one it used.

---

## 2. Weeks 1 to 4: the handoff programme

The first four weeks asked the question in its simplest form: **let the 1.5B start
an answer, cut it off, and let the 7B finish.** One model per question was the
baseline; the handoff was the treatment.

### What we established

**The models behave as published.** The 1.5B scores 74.91 on GSM8K and 54.80 on
MATH-500; the 7B scores 91.74 and 76.40. All four within 1.71 points of Qwen's own
figures, which is what tells us the prompt, chat template and scoring are correct
rather than accidentally measuring something else. (`tables/baselines.csv`,
`tables/reference_check.csv`)

**The big model inherits the small model's mistakes.** If the 1.5B's full answer was
right, continuing from its cut-off prefix succeeds 97 to 99% of the time. If it was
wrong, the continuation usually fails too, 27 to 64%, and worse the longer the
prefix. **This is the finding the whole project rests on:** handoff adds nothing by
itself. All the value is in knowing when to hand off. (`tables/handoff.csv`)

**There is a lot of headroom, in principle.** Pick, per question, the cheapest
option that happens to be right. That reaches 95.83 at cost 545 on GSM8K, above the
7B's accuracy at a third of its cost, choosing "small alone" for 75% of questions.
It is an oracle and not reachable. It is also the gap worth chasing.
(`tables/ceiling.csv`)

**Signal hunt, attempt 1: the model's own confidence. Mediocre.** Seven features of
the 1.5B's answer, including mean and minimum token logprob, predict "this answer is
right" at AUC 0.80 on GSM8K and 0.87 on MATH-500. Routers built on them never beat
the 7B on cost at the operating points we chose. (`tables/w2_router2_auc.csv`)

**Signal hunt, attempt 2: sample agreement. Much better, and unaffordable.** Draw
extra samples from the 1.5B and measure how often they agree with its greedy answer.
AUC reaches 0.94 at k=4 on MATH-500. But the extra samples are charged in full, so
the router pays a floor cost of 906 to 1,506 units before routing anything, against
a 7B cost of 1,461. At k=4 on GSM8K the floor exceeds the entire budget. **The best
signal we found is the one we cannot afford.** (`tables/w2b_agreement_auc.csv`,
`tables/w2b_budget_readout.csv`)

**Signal hunt, attempt 3: cheap agreement. Closed, with a clean mechanism.** The
obvious fix is to truncate the extra samples. It does not work, under any of six
agreement definitions. The reason is the useful part: **AUC tracks the fraction of
samples that have finished.** Agreement is not a property of partial reasoning that
we can read early; it only exists once a sample has produced an answer. A truncated
sample pays tokens for nothing. This closed the direction deliberately rather than
leaving it as a maybe. (`tables/w3_trunc_agreement_auc.csv`)

**Two controls, to keep us honest.** Making the small model vote with itself does
not approach the 7B: it tops out 11 to 13 points below while costing the same or
more. And a router that escalates a random fraction of questions, with no signal at
all, traces a line between small-alone and big-alone that **none of our Week 2
operating points beat.** Judged across the whole curve rather than at those points
the picture reverses, with the best logprob router worth +3.22 [+2.02, +4.44] on
GSM8K at about half the big-alone budget, but the lesson stuck: the floor is not
small-alone, it is what a coin flip buys at the same price.
(`tables/w4_selfconsistency.csv`, `tables/w4_random_routing.csv`)

**And then the measurement problem.** A paired bootstrap put 95% intervals of ±1.5
to ±4.4 points around every system we had. The comparisons we cared about needed
2,559 questions on GSM8K and 4,239 on MATH-500 for 80% power at one point. We had
1,319 and 500. **Most of Weeks 1 to 4 was underpowered, and we could not tell which
differences were real.** (`tables/w4_power.csv`)

### What Weeks 1 to 4 add up to

A real mechanism (handoff inherits mistakes), a real signal that is too expensive
(agreement), a weak signal that is free (logprobs), a closed direction (truncation),
and a measurement apparatus too small to resolve what we were arguing about.

That last point is what Week 5 was built to fix.

---

## 3. Week 5, part one: rebuilding the foundations

Before running anything new we fixed the thing that made Weeks 1 to 4 hard to read.

**New splits with a real train/dev/test separation.** 2,500 train, 1,500 dev, and
3,473 (GSM8K) / 4,500 (MATH) test questions, sized from the Week 4 power analysis.
Train fits parameters, dev makes every selection decision, test is read once per
claim. Weeks 1 to 4 had no dev set and cross-fitted thresholds on halves of test,
which is sound but leaves nothing held out. (`prereg/PROTOCOL.md`)

**A third model.** The 3B sits between the 1.5B and the 7B. This was Connor's
suggestion and it turned out to matter more than any of us expected (see §5).

**A surprise we had to chase down.** The new dev splits scored far higher than Week
1: the 1.5B at 86.33 on GSM8K against 74.91. Two things had changed at once, a vLLM
upgrade and the question pool, so we separated them: re-running the Week 1 question
sets on the current stack moved accuracy by less than the noise on all four
model-dataset pairs, while the pool effect was +12.34 on GSM8K and +6.13 on MATH.
**The Week 1 to 4 numbers stand; the new splits are simply easier questions**, drawn
from the datasets' train pools. This also broke a pre-registered check, so GSM8K is
now reported as a train-pool result with no claim carrying over to the canonical
split. (`tables/w5_stack_vs_pool.csv`, `tables/w5_pool_check.csv`)

**The unbudgeted endpoints on the new splits**, n=1500, which is the honest picture
of what these three models can do with no cap:

| | 1.5B | 3B | 7B | best possible routing |
|---|---|---|---|---|
| GSM8K | 86.33 | 91.53 | **95.53** | 96.87 at cost 405 |
| MATH | 63.33 | 73.27 | **81.13** | 84.80 at cost 1522 |

Note the ordering: **with no budget, bigger is better, monotonically.** Keep that in
mind for §5, where it reverses. And note the ceiling: perfect per-question routing
gets the 7B's accuracy on GSM8K at roughly a quarter of its cost.
(`tables/w5_baselines.csv`, `tables/w5_ceiling.csv`)

---

## 4. Week 5, part two: what the gateway experiment actually is

This is experiment 2 in the proposal, and it is a **different shape** from Weeks 1
to 4. The earlier work asked "what signal predicts the small model is wrong". The
gateway asks a systems question:

> Put a separate, cheap decision model in front of three frozen workers. Let it pick
> who generates the next chunk of the solution, at the start and again every 256
> tokens. Under a fixed compute budget, does that beat using one model?

Four things changed from the handoff setup, and all four matter:

1. **Three workers**, not two.
2. **Repeated decisions.** The controller decides at the start and at every 256-token
   checkpoint, so a question's answer can be written by several workers in turn.
3. **A hard budget.** 2,048 weighted units per question. At 5 units a token, that
   allows the 7B at most 409 tokens.
4. **A separate controller**, not the worker prompting itself. Varun owns the
   self-routing version, Connor and I own this one.

The budget is the part that quietly changes everything, and §5 is mostly about that.

The seven planned stage 1 conditions are in `prereg/PLAN_gateway_midway.md`. We ran
six of them; **Self route 2 is Varun's and is not in our results yet**, so the
gateway-versus-self-routing comparison the plan is built around is still open.

---

## 5. Week 5, part three: the results, in the order we learned them

All on the same 100 frozen dev questions per dataset, seed 10703, budget 2,048,
checkpoint 256. Twelve conditions, zero fallbacks.

### Result 1: the budget inverts the model ordering

This is the most important thing we found, and it was not something we set out to
measure. We paired each worker's capped run against its uncapped run on the same
questions:

| | uncapped | capped | difference | stopped on the budget |
|---|---|---|---|---|
| GSM8K 1.5B | 88.0 | 88.0 | 0.0 [-3, +3] | 0 of 100 |
| GSM8K 3B | 95.0 | 93.0 | -2.0 [-5, 0] | 1 |
| GSM8K 7B | 94.0 | 89.0 | **-5.0** [-10, -1] | 10 |
| MATH 1.5B | 65.0 | 58.0 | **-7.0** [-12, -3] | 0 (9 hit the token cap) |
| MATH 3B | 74.0 | 72.0 | -2.0 [-8, +3] | 14 |
| MATH 7B | 84.0 | **45.0** | **-39.0** [-49, -29] | **64 of 100** |

**Under the cap the 7B is the worst single worker on MATH**, 13 points below the
1.5B. It is not worse at maths; it is cut off before it finishes, on 64 of 100
questions. The 3B becomes the best single worker on both datasets.

So every routing claim we make is a claim about routing *under a budget that
penalises the expensive worker*, not about routing in general. That has to be said
out loud in the report, because the unbudgeted table in §3 says the opposite.
(`tables/w5_s1_budget_effect.csv`)

### Result 2: the off-the-shelf controller does not read the question

The plan called for an existing decision model (Laya) as the controller. Before
spending GPU time I checked it on 30 train questions: it picks the small worker
30 out of 30 times on GSM8K in the canonical option order, but 26 of 30 when the
options are listed in reverse. **It is sensitive to the order we list the choices
in and insensitive to the question.** That is not reading the state. Adding the 3B
as a third option made it more degenerate, not less.

Inside the real gateway it did switch, 0.12 to 0.18 times per question, and bought
nothing resolvable. We are not carrying it forward, and any future off-the-shelf
controller gets that permutation check before it gets a run.

### Result 3: our own controller, and what it is

Since Laya was not usable, I built the controller the Week 2 logprob work pointed
at. **The rule: after each 256-token chunk, take the mean logprob of the tokens just
emitted. If it falls below a threshold, move one step up the cost order.** The
threshold is fit on 300 train questions by Youden's J: -0.0727 on MATH at AUC 0.789,
-0.0854 on GSM8K at AUC 0.759.

This is the Week 2 signal asked at a checkpoint instead of after a finished answer,
which is what makes it affordable: it reads tokens we were generating anyway. It
costs microseconds per decision against Laya's 0.28 to 1.11 seconds.

One limit worth knowing: on GSM8K, **117 of 300 train questions finish inside their
first segment**, so no checkpoint controller can route them at all. On MATH only 26
do.

### Result 4: the stage 1 scoreboard

| condition | GSM8K acc / cost | MATH acc / cost |
|---|---|---|
| 1.5B alone | 88.0 / 309 | 58.0 / 648 |
| 3B alone | **93.0** / 602 | **72.0** / 1075 |
| 7B alone | 89.0 / 1421 | 45.0 / 1861 |
| gateway 2, Laya | 88.0 / 470 | 62.0 / 775 |
| gateway 3, Laya | 87.0 / 297 | 60.0 / 661 |
| gateway 3, initial decision only | 88.0 / 297 | 58.0 / 646 |
| confidence, 2 workers | 90.0 / 389 | 61.0 / 986 |
| confidence, 3 workers | 90.0 / 316 | 63.0 / 782 |

On first reading this looked like our first win: the three-worker confidence
controller beat always-small on MATH by 5.0 points [1.0, 10.0], resolved, and was
the only condition sitting above the equal-cost blind control on both datasets.

**The two-worker version is a genuine negative and explains a mechanism.** It loses
to the blind control by 8.08 [1.26, 17.58]. With only the 1.5B and 7B on the roster,
escalating has to jump to a worker that cannot finish inside the cap, and it hits
the cap on 21 of 100 questions against 13 for the three-worker version. **The 3B
earns its place as a survivable escalation target, not as a destination.** That is a
sharper answer to the plan's "does the 3B help" question than the roster comparison
alone gives. (`tables/w5_s1b_*`)

### Result 5: how much was ever available

A routing number means nothing without the headroom above it, and we had a floor but
no ceiling. The ceiling costs no GPU time, because the three standalone runs already
say which workers got each question right and what each spent. The policy that picks
the cheapest correct worker per question:

| | ceiling | its cost | all three agree | nobody right | routing-sensitive |
|---|---|---|---|---|---|
| GSM8K | 96.0 [92, 99] | 334 | 82% | 4% | **14%** |
| MATH | 79.0 [71, 87] | 732 | 33% | 21% | **46%** |

**On MATH a perfect chooser reaches 79.0 while spending less than our controller
spends to reach 63.0.** Sixteen points are available at a price we are already
paying, so the idea is not dead.

It also reframes the scoreboard honestly. As a share of the gap between always-small
and the ceiling, our controller captures **0.238** on MATH; **always-using-the-3B
captures 0.667.** The best fixed policy captures more of the routing gap than our
router does, on both datasets. That is the bar.

And it explains GSM8K better than the power analysis did: only 14% of its questions
are routing-sensitive at all. More questions cannot fix that; a smaller chunk size
might. (`tables/w5_s1_routing_ceiling.csv`)

### Result 6: the win does not replicate

PROTOCOL.md required run-to-run noise to be re-measured on the new splits. We got it
free at first: the `gateway 3 initial only` condition routed 100 of 100 questions to
the small worker and never switched, which makes it the same policy as always-small,
run separately. The two disagreed on 4 of 100 answers, difference 0.0 [-4, +4].

So we ran two deliberate replicates, identical flags, same questions:

| policy, run twice | accuracy | paired difference | flipped | cost |
|---|---|---|---|---|
| always-small | 58.0 to **63.0** | **+5.0 [+1.0, +10.0]** | 5 of 100 | 648 to 604 |
| confidence 3 | 63.0 to 61.0 | -2.0 [-6.0, +2.0] | 4 of 100 | 782 to 782 |

**Always-small, run twice, differs from itself by a statistically resolved 5.0
points**, the same size as the gain we had just reported for the controller over
that worker. On the fresh pair the controller sits 2.0 points *below* always-small.

Five flipped answers did that. The paired bootstrap resamples *questions*, the two
runs agree on 95 of them, so its interval describes question sampling and bounds
nothing about the serving stack. At n=100 **a resolved pair is necessary and not
sufficient**, and no MATH margin under about 10 points is a finding until it is
replicated.

The stage 1 claim stays in the record with this correction beside it rather than
being quietly edited away. (`tables/w5_s1c_replicate_drift.csv`)

### Result 7: the two design fixes the ceiling pointed at

The ceiling said our controller was paying oracle prices for 16 fewer points, so
cost was the axis to attack. Two changes, one at a time:

| condition | acc | cost | de-escalations |
|---|---|---|---|
| confidence 3 | 63.0 | 782 | not available |
| + can step back down | 63.0 | 770 | 15, with 87 already at the floor |
| + opens on the 3B | 70.0 | 1203 | not available |
| both | 71.0 | 1095 | 56 |
| 3B alone, for reference | **72.0** | 1075 | n/a |

**Stepping back down works, and only as a cost lever.** On the variant that opens at
the 3B it fires 56 times and takes 9% off the bill for +1.0 point. On the one that
opens at the 1.5B it has nowhere to go: 87 of its decisions report no floor beneath
them.

**Opening at the 3B buys the 3B's accuracy at the 3B's price.** 71.0 at 1095 against
72.0 at 1075, a difference of +1.0 [-6.0, +8.0]. The controller is adding nothing on
top of the worker choice. (`tables/w5_s1c_*`)

### Two bugs we found in our own measurement code

Both were in code I wrote, both would have flattered or damned real results, and
both now have regression tests.

1. **The blind-control verdict was one-sided.** `beats_blind_at_05` read false both
   for a genuine tie and for a significant loss, and the printout called both "not
   distinguishable". The two-worker controller's significant loss was displayed as a
   tie.
2. **Duplicate standalone runs silently moved the blind control.** The control is
   built from whichever conditions report a fixed worker, collected into a dict keyed
   by worker name, so passing both always-small runs kept the last one silently. The
   same controller read -3.39 against one baseline and +0.61 against the other. Now
   refused outright.

---

## 6. What we can claim at the midpoint

**Claims we can make.**

1. A fixed compute budget can invert the ordering of model sizes. Under a
   2,048-unit cap the 7B is the worst single worker on MATH, 13 points below the
   1.5B, because it is cut off on 64 of 100 questions. Large and clean.
2. Perfect per-question routing is worth 16 points on MATH at no extra cost, and
   only 14% of GSM8K questions are routing-sensitive at all. The opportunity is real
   and it is dataset-dependent.
3. The roster matters in a specific way: a two-worker controller loses to a blind
   mixture because escalation must jump to a worker that cannot finish, while the
   three-worker version does not. The middle tier is valuable as a survivable
   escalation target.
4. An off-the-shelf typed-choice decision model was order-sensitive and
   question-insensitive, and bought nothing. Measured before spending GPU time.
5. Run-to-run drift on this stack is large enough that a policy differs from itself
   by a resolved 5.0 points at n=100. This governs how every number above is read,
   and it is a methodological finding in its own right.

**Claims we cannot make.**

- **No controller we built separates from its own cheap worker.** The apparent +5.0
  was drift.
- **Nothing beats always using the 3B.** Our best condition reaches 71.0 at 1095
  against 72.0 at 1075. Indistinguishable, on both axes.
- **Nothing about gateway versus self-routing.** That comparison needs Varun's
  Self route 2, which we do not have.
- **Nothing about GSM8K routing.** 0 of 28 pairs resolve at n=100, and the ceiling
  explains why: too few questions are routing-sensitive.
- **Nothing about joint RL**, which is the proposal's actual novelty claim. Every
  controller so far is frozen and hand-fit.

**The honest one-paragraph summary.** Stage 1 sized the conditions rather than
separating them. The budget, not the controller, is what drives the results we can
see, and our measurement precision at n=100 is worse than the effects we are
hunting. What we have is a working three-worker gateway, a controller that costs
microseconds and does read the state, a measured ceiling that says 16 points are
available, and a clear account of why we cannot yet reach them.

---

## 7. What to run next, and why

In rough order of information per GPU hour.

1. **Replicate the full condition set, not one pair.** We have one drift
   measurement from two runs. Five more runs give a variance estimate across runs,
   which is what any claim at this n needs. Cheapest thing that upgrades every
   number above.
2. **The budget curve** (registered stage 2): the same conditions at 1,024 and
   4,096. Our strongest result is that the cap decides the ordering; this turns it
   into the report's figure. Prediction to register first: at 4,096 the 7B gets 819
   tokens, MATH 7B recovers toward 84, and the controller's edge over always-small
   shrinks, because escalation only pays when the expensive worker can finish.
3. **More MATH dev questions, not more GSM8K.** The power table says n=534 resolves
   5 points against always-3B and n=610 resolves our controller against Laya's. On
   GSM8K, 82% of questions are answered identically by all three workers, so n is
   the wrong lever; a 128-token chunk would be the right one, run as its own
   single-variable change.
4. **Log every worker's continuation at every checkpoint on train.** Run once on
   ~300 MATH train questions, this is a branching tree we can train and evaluate any
   controller against with no further generation. Without it, every policy change
   needs a fresh rollout and RL on one GPU is unaffordable; with it, the proposal's
   "train the gateway while workers stay frozen" becomes a CPU job. **This is the
   highest-leverage thing on the list for the final report.**
5. **Then the RL comparison the proposal actually asks for**, on that simulator:
   reward = correct minus lambda times cost, lambda chosen on dev, with the
   one-parameter threshold rule as the baseline to beat. If a learned policy cannot
   beat a single logprob threshold, that is a real finding and the plan says to
   preserve it rather than swap the router.

Still owed from the plan: Varun's Self route 2, the matched (restricted) Gateway 2
that needs his first-worker and escalation rules, and a budgeted-only stage 1
figure.
