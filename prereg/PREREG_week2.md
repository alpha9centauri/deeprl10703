# handoff-rl, Week 2 part 1 pre-registration

Written and committed **before any GPU run this week**. Current time at writing:
**2026-11-04 13:34 PST**. Week 1's pre-registration is `PREREG.md`; this file only
covers the two router baselines and the ceiling breakdown.

## Honesty note on the step 1 predictions

The task lists the ceiling breakdown as step 1 and the pre-registration as step 2,
so I ran the breakdown first. That means the step 1 counts below were **already on
screen when I wrote them down**: they are not blind predictions and should not be
read as evidence of calibration. They are recorded for completeness only, and
marked as such in the comparison table. **The router predictions in this file are
blind**: no GPU run has happened, no log-probs exist yet, and no feature has been
computed.

## What is measured

- For each router, the **accuracy-vs-cost curve** traced by sweeping its control
  parameter (a threshold percentile for Router 1, lambda for Router 2).
- For each router, **one chosen operating point** per dataset, selected by the
  cross-fitted rule in step 6, plus the accuracy, the mean cost, the cost as a
  percentage of big alone, and how often each option was chosen there.
- The **AUC** of Router 2's "small alone is right" classifier on held-out halves.
- Everything is reported at c_b = 5 (main) and repeated at c_b = 3 and c_b = 10.

Both routers decide **after the small model has produced its complete answer**,
using only features of that answer. No question's own correctness is used to make
its own decision, and every decision is cross-fitted: a rule tuned on half A is
applied only to half B and vice versa, so no question is judged by a rule that saw
it.

## Cost accounting (the interpretation this week turns on)

The stated rule is `cost = small_tokens x 1 + big_tokens x c_b`, and: *if the small
model runs to the end and then the question is sent on, the small model's tokens
still count - they were already spent.* Both routers run the small model to
completion on **every** question before deciding. So, inside a router:

| Router option | Cost per question |
|---|---|
| keep the small answer | `small_tokens` |
| send to big alone | `small_tokens + big_tokens x c_b` |
| hand off at 25 / 50 / 75% | `small_tokens + handoff_big_tokens x c_b` |

Note the handoff options are charged the **full** small token count, not the length
of the prefix: the whole small answer was generated before the router chose. This
is what makes the routers more expensive than the Week 1 handoff points, which were
charged only the prefix, and the two are therefore not directly comparable on the
plot even though both appear on it. I will say so in the report rather than quietly
mixing them.

The comparison baseline **"big alone" means the Week 1 big-alone system**, which
never runs the small model at all: accuracy 91.74 / cost 1460.8 on GSM8K, and
76.40 / 3119.6 on MATH-500 at c_b = 5. That is the system a router has to beat, so
it is also the denominator for "percentage of big alone's cost" and the normaliser
`mean_big_alone_cost` in Router 2's objective.

## Success criterion for this week

On a dataset, success requires **at least one router** with an operating point that
is **both**:

1. within **1 point** of big-alone accuracy (>= 90.74 on GSM8K, >= 75.40 on MATH-500), and
2. at **no more than 60%** of big-alone mean cost at c_b = 5 (<= 876.5 on GSM8K, <= 1871.8 on MATH-500).

Reported pass/fail per dataset.

## Predicted numbers

Machine-readable copies in `prereg_week2_predictions.json`.

### Router operating points at c_b = 5 (blind)

| Dataset | Router | Predicted accuracy | Predicted mean cost | Predicted % of big alone |
|---|---|---|---|---|
| GSM8K | 1a (boxed log-prob -> big alone) | 91.0 | 1120 | 77% |
| GSM8K | 1b (boxed log-prob -> handoff 25%) | 89.8 | 1150 | 79% |
| GSM8K | 2 (supervised, 5 options) | 91.2 | 1100 | 75% |
| MATH-500 | 1a | 75.5 | 2790 | 89% |
| MATH-500 | 1b | 73.5 | 2300 | 74% |
| MATH-500 | 2 | 75.6 | 2700 | 87% |

**Predicted outcome: FAIL on both datasets.** The reasoning: because the small
model always runs first, its tokens are a floor on cost (311.4 on GSM8K, 610.8 on
MATH-500), and every routed question then adds nearly the whole big-alone cost on
top. The 60% cost bar allows routing at most ~39% of GSM8K questions and ~40% of
MATH-500 questions. With a perfect confidence oracle that would be enough - routing
exactly the 25.1% of GSM8K questions the small model got wrong costs 678 (46% of
big alone) and scores 93.8 - but a log-prob confidence score is not that good. I
expect it to need to route roughly half the questions to reach the accuracy bar,
which lands around 75-80% of big-alone cost on GSM8K and worse on MATH-500, where
the small model is both weaker and much more expensive relative to the big model.

Router 1b I expect to fail on accuracy rather than cost on GSM8K: the 25% handoff
only rescues 64.35% of the questions the small model got wrong, against 75.23% for
big alone, and handing off every question caps it at 89.54.

### Router 2 AUC for "small alone is right" (blind)

GSM8K **0.80**, MATH-500 **0.78**.

### Step 1 counts (NOT blind - already computed, see the honesty note)

Ceiling choice at c_b = 5: GSM8K 988 small / 66 h25 / 67 h50 / 86 h75 / 57 big /
55 nothing; MATH-500 273 / 37 / 39 / 42 / 28 / 81.
Small-wrong rescue: GSM8K 70 / 12 / 8 / 150 / 91 and 249 by big alone; MATH-500
35 / 6 / 4 / 81 / 100 and 125 by big alone.

## What would make me doubt the result

- A consistency check below 97% in step 3, which would mean asking vLLM for
  log-probs changed the decoding and the Week 1 handoff results no longer line up
  with the small-model run they were cut from.
- An AUC near 0.5, which would mean the log-prob features carry no signal about
  the small model's correctness and both routers are effectively random.
- A router operating point whose accuracy is *above* big alone, which would suggest
  the cross-fitting leaked.

---

# Amendment, 2026-11-04 13:52 PST

Committed before step 4 runs. **The original predictions and the success criterion
above are unchanged and were not edited.**

## The identical-text gate is replaced

Step 3 as originally written required that a rerun of the small model reproduce at
least 97% of the Week 1 outputs verbatim. It produced 76.27% on GSM8K and 34.60% on
MATH-500. The cause is that batched greedy decoding in vLLM is not bitwise
repeatable: outputs share a common prefix and then diverge mid-generation (median
first difference ~31% through the answer; 3 of 1319 GSM8K outputs and 0 of 500
MATH-500 outputs differ at the first token), and the divergence rate scales with
output length. Aggregate behaviour barely moves - accuracy 74.91 -> 74.83 and
54.80 -> 56.40, mean tokens 311.4 -> 309.6 and 610.8 -> 610.1 - so the gate was
testing bitwise repeatability, which this stack does not offer, rather than testing
anything about the measurement.

**The gate is therefore replaced.** Log-probs are now obtained by *scoring* the
Week 1 outputs rather than regenerating them: the exact Week 1 prompt followed by
the exact Week 1 output is run through the small model with `prompt_logprobs=0` and
`max_tokens=1`, and the log-prob of each output token is read off the prompt. The
new gate is that re-tokenising each Week 1 output reproduces its recorded token
count on at least 99% of questions, so the log-probs line up with the right tokens.

The step 3 log-prob rerun is kept only as a record of run-to-run noise
(`tables/w2_run_noise.csv`); its outputs are not used for the routers.

## What this changes downstream

Features, small-model correctness and small-model token counts in steps 4 to 6 all
come from the **Week 1** small-model outputs. Small alone, the handoff results and
the router features therefore all derive from the same text, which the original
plan could not guarantee.

Two engine settings differ for the scoring pass, and only for it:
`gpu_memory_utilization` 0.60 instead of 0.85, `max_num_batched_tokens` 2048, and
`enforce_eager`. `prompt_logprobs` materialises a distribution over the whole
151,936-token vocabulary for every prompt token in a step, and at the Week 1
settings that is a ~5 GiB allocation on top of a 0.85 KV reservation, which OOMs on
a 24 GB card. These knobs bound how much work is in flight; they do not change the
log-prob of a token given its prefix. Decoding settings proper - greedy, the prompt,
the chat template - are untouched, and nothing is regenerated.

## Added to the reported output

- `tables/w2_run_noise.csv`: accuracy Week 1 vs rerun, the difference, and
  per-question correctness agreement. The final report states whether each router's
  margin against big alone is larger than this noise.
- `tables/w2_logprob_alignment.csv`: the new gate's numbers, plus the share of
  Week 1 output tokens whose scored log-prob is the highest-probability token at
  that position (reported, not a gate).

`scikit-learn` is added to the `handoff-rl` environment for Router 2: it needs
logistic regression on standardised features and an AUC. The version and whether
numpy changed are reported.
