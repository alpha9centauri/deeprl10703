# E1 results: when should a small model ask for help?

MATH test, 4,500 questions, run 2026-12-01. Preregistered in `prereg/PREREG_E1.md`
(commit `89e5b01`), before any E1 data existed. Policy code last changed at `833e6e0`,
before any data was pulled. Everything below the "Exploratory" heading was decided after
the preregistered results were seen.

## The short version

- **The price controls the decision.** With the language model's training taken out, the
  handoff rate falls monotonically as λ rises, in all 5 seeds. Whatever made λ
  ineffective in the GRPO runs is in how the model was trained, not in the reward.
- **The best policy tries first.** It hands off mid-solution in 92% of its handoffs, at a
  median of 256 tokens, and almost never asks before trying. Imitating a hindsight oracle
  can never produce that behaviour.
- **Learning when to stop beats a fixed rule** (+2.17 reward × 100, Holm p = 0.0004), and
  beats never asking (+1.08, exploratory). Against the best dev-selected policy that
  decides at the start, the gain (+0.76) is not resolved.
- **Policy gradient is the weakest solver here.** REINFORCE under-performs a supervised rule
  at the start and dynamic programming at stopping, with identical information.

## Setup

1.5B and 7B Qwen2.5-Instruct, greedy, generated fresh in one pass. The environment is a
cache: a frozen 1.5B and a 7B that restarts, so every reward is a lookup. Reward is
1[correct] − λ · (T_small + 5 · T_big) / C̄ with C̄ = 3,101. Primary λ = 0.3. Fitted on
train (2,500), every choice made on dev (1,500), test (4,500) used once.

## Preregistered results, test, λ = 0.3

| policy | accuracy | cost | reward | handoff | of which mid-solution |
|---|---|---|---|---|---|
| 1.5B alone | 55.7 | 616 | 0.497 | 0% | |
| 7B alone | 75.7 | 3,144 | 0.453 | 100% | |
| hindsight oracle | 78.4 | 1,222 | 0.665 | 23% | |
| A1 supervised, at start | 65.5 | 1,639 | 0.496 | 34% | 0% |
| A2 REINFORCE, at start, 5 seeds | 61.4 | 1,177 | 0.500 | 24% | 0% |
| S1 threshold rule | 72.4 | 2,462 | 0.486 | 63% | 46% |
| S2 myopic supervised | 73.3 | 2,498 | 0.491 | 61% | 45% |
| **S3 optimal stopping** | **63.2** | **1,286** | **0.508** | **21%** | **92%** |
| S4 REINFORCE stopping, 5 seeds | 64.5 | 1,649 | 0.486 | 32% | 100% |

| test | result | verdict |
|---|---|---|
| **H1** λ controls the handoff rate | Spearman ρ = −1.0 in every seed; pooled −0.989, p ≈ 10⁻²⁴ | **holds** |
| **H2** best stopping (S3) vs best at-start (A2, chosen on dev) | +0.76 reward × 100 [−0.16, +1.68], Holm p = 0.10 | not resolved |
| **H3** learned stopping (S3) vs threshold rule (S1) | +2.17 [+1.13, +3.25], Holm p = 0.0004 | **holds** |

### Predictions against actuals

From `e1_predictions_vs_actual.csv`. Hits: both test accuracies, C̄, H1, and the median
time of a mid-solution handoff (predicted 256, actual 256). Misses worth naming:

- **Share of handoffs mid-solution: predicted 25%, actual 92%.** The largest miss, and the
  main finding. The prediction assumed the question would carry most of the signal. It
  barely carries any: A1, which sees only the question, does no better than never asking
  (exploratory, below).
- **H2 interval was predicted to exclude zero.** The direction holds, at half the size.
- **H3 was predicted to be unresolved at +0.5.** It came in at +2.17, resolved.
- **A3 budget error, predicted within 10%, maximum 38%.** On average the constrained policy
  lands within about ±12% of its budget. The 38% is one seed at the lowest budget.

## Exploratory

`e1_exploratory.json`, from `e1/explore.py`, which refits A1 and S3 and checks they
reproduce the numbers above exactly.

**Against never asking, test reward × 100 at λ = 0.3:** S3 +1.08 [+0.32, +1.86];
A1 −0.11 [−1.04, +0.85]; S3 minus A1 +1.19 [+0.16, +2.22]. Deciding from the question
alone earns nothing over never asking. Deciding from the attempt does.

**Equal cost, along the whole frontier:**

| λ | cost | S3 accuracy | A1 at that cost | S3 − A1 | S3 − random |
|---|---|---|---|---|---|
| 0.05 | 2,942 | 74.8 | 75.1 | −0.4 | +0.7 |
| 0.1 | 2,591 | 72.4 | 73.0 | −0.6 | +1.0 |
| 0.2 | 1,972 | 68.4 | 68.2 | +0.2 | +2.0 |
| 0.3 | 1,286 | 63.2 | 62.2 | **+1.1** | **+2.3** |
| 0.5 | 855 | 58.9 | 58.2 | +0.7 | +1.3 |
| 1.0 | 662 | 56.2 | 56.2 | 0.0 | +0.2 |

**Trying first pays at low and middle budgets and stops paying at high ones.** With
little budget, the attempt tells you which few questions are worth a 7B call. With a
large budget you hand off most hard questions anyway, and the tokens spent trying become
waste. That is the same window shape the gateway's budget sweep found.

**By difficulty, S3 at λ = 0.3:**

| MATH level | n | 1.5B | 7B | S3 | handoff | mid-solution |
|---|---|---|---|---|---|---|
| 1 | 394 | 86.8 | 93.4 | 88.8 | 10% | 97% |
| 2 | 804 | 73.9 | 89.4 | 79.7 | 14% | 97% |
| 3 | 1,026 | 67.1 | 84.0 | 72.9 | 18% | 97% |
| 4 | 1,086 | 51.3 | 74.0 | 60.5 | 23% | 90% |
| 5 | 1,190 | 27.3 | 54.9 | 37.8 | 29% | 89% |

It asks more as questions get harder and gains most there (+10.5 points at level 5),
but it tries first at every level.

**The reward surface is flat near the optimum.** REINFORCE seeds for the stopping policy
hand off anywhere from 24% to 42% of questions, yet their test rewards fall within 0.002
of each other. Many operating points are nearly equally good at λ = 0.3, so seed noise
moves the operating point a long way while barely moving the reward. That is a plausible
reading of the wide handoff-rate spread across seeds in the GRPO runs as well.

## Limits

- **E1 trains shallow policies on a frozen model.** The RL here is REINFORCE, constrained
  REINFORCE and dynamic programming over linear features, not training of the language
  model. That is E2.
- **One greedy generation per question.** Every policy is compared on the same cached
  answers, so generation drift does not bias the comparisons, but absolute accuracies would
  move under regeneration.
- **Test is about 6 points harder than dev** for every policy. Orderings agree between dev
  and test.
- **The H2 comparison that resolves, S3 against A1, is exploratory.** The preregistered one,
  against the dev-selected A2, does not.

## What it means for the rest of the program

- **E2 (training the model itself):** the target is S3's frontier, and specifically its
  behaviour of trying for about 256 tokens and then deciding. H1 says the reward is not the
  obstacle. The REINFORCE result says plain policy gradient is the weak point, so a value
  baseline or critic is worth building in from the start.
- **E3 (what to hand over):** strongly motivated. Mid-solution handoffs are not an edge case
  here, they are nine in ten of all handoffs, so what the 7B receives at the moment of
  handoff matters.
