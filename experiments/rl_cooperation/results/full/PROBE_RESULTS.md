# Probe check: does the 1.5B know when it is failing?

MATH, run 2026-12-02. Preregistered in `prereg/PREREG_PROBE.md` (`31554b0`), amended
before test (`703fc8a`). Hidden states from `probe/extract.py`; analysis in
`probe/analyze.py`. Outputs: `probe_auroc.csv`, `probe_policies.csv`,
`probe_diagnosis.csv`, `probe_tests.json`.

## Verdict: stop

| outcome, test, λ = 0.3 | result | predicted |
|---|---|---|
| **1.** Best hidden-state policy minus never asking, reward × 100 | **−1.13** [−1.67, −0.58] | +2.5 (surprised outside 0 to +6) |
| **2.** Hidden-state policy minus the logprob policy of the same kind | **−0.93** [−1.48, −0.38] | +1.0 |
| Secondary: gain policy, which also predicts the 7B, minus never asking | +0.51 [−0.03, +1.05] | |
| Hindsight oracle minus never asking | +16.80 | |

Dev chose the after-answer policy. It hands off on 9.6% of test and loses. By the
preregistered rule, no further handoff RL.

## The 1.5B does know when it is failing

Test AUROC for predicting whether the 1.5B's own answer is right:

| point in the answer | hidden state | E1's logprob features |
|---|---|---|
| t = 0, before writing anything | **0.842** | 0.839, the question embedding |
| 64 tokens | 0.753 | 0.629 |
| 128 | 0.766 | 0.684 |
| 256 | 0.769 | 0.729 |
| 512 | 0.711 | 0.713 |
| end of the answer | **0.886** | 0.863 |

Before it writes a single token, its state ranks its own failures at 0.84. That is well
above the 0.72 predicted (surprised outside 0.60 to 0.80). Early in the answer, the hidden
state carries more than the visible logprobs. By the end, the two are close.

## But what it knows is difficulty, not rescuability

By fifth of the probe's predicted 1.5B correctness, end of answer, test:

| fifth | predicted | 1.5B right | 7B right | rescuable (1.5B wrong, 7B right) |
|---|---|---|---|---|
| 1, most likely to fail | 0.12 | 7.8% | **41.3%** | 35.8% |
| 2 | 0.42 | 31.1% | 63.2% | 36.6% |
| 3 | 0.69 | 59.7% | 81.1% | 25.7% |
| 4 | 0.86 | 83.7% | 94.2% | 12.2% |
| 5 | 0.95 | 96.2% | 98.6% | 3.1% |

A handoff at λ = 0.3 costs about 0.30 in reward: 5 × 629 7B tokens. Even in the fifth the
1.5B is surest to fail, the 7B's edge is 0.335, so a handoff gains about 0.03. The
questions the 1.5B can tell it will fail are mostly hard for the 7B too.

The same 1.5B states predict the 7B's correctness about as well (0.83 to 0.84 AUROC). They
predict **rescuability, the only thing that pays, at 0.645 from the question and 0.722 at
the end.** The oracle's 17 points come from the 21% of questions that are rescuable, and
from inside the 1.5B those look like questions both models fail.

## What it means

**The bottleneck is not the small model's self-knowledge. It is knowledge of the partner.**
That explains the whole sequence:

- E1's policies found about 1 point.
- Wave 1's GRPO collapsed to never handing off at λ = 0.3 and above. Given these numbers,
  that is close to optimal, not a training failure.
- A probe that sees more than any policy did still cannot find the gain.

The deferral decision can reach the oracle's gain only with information about whether the
**7B** will succeed on this particular question. The 1.5B does not have that information.

---

# The partner's side: does the 7B's read of the question find the rescuable failures?

Preregistered as Amendment 2 (`dc549cd`), before any 7B state was extracted. Analysis in
`probe/partner.py`. Outputs: `partner_auroc.csv`, `partner_policies.csv`,
`partner_tests.json`.

## Verdict: out of reach, as predicted

| outcome, test, λ = 0.3 | result | predicted |
|---|---|---|
| **P1.** Cascade minus never asking: consult the 7B where the 1.5B looks likely to fail, hand off on the two probes' difference | **−0.25** [−0.67, +0.19] | +1.0 |
| **P2.** Cascade minus the 1.5B-only gain policy | **−0.75** [−1.32, −0.20] | +0.5 |
| Same cascade with consultation free, an upper bound | +1.00 [+0.28, +1.71] | +2.0 |
| Hindsight oracle minus never asking | +16.80 | |

| test AUROC | from the 1.5B's state at the question | from the 7B's state at the question |
|---|---|---|
| that model's own correctness | 0.842 | 0.852 |
| rescuable (1.5B wrong, 7B right) | 0.645 | **0.649** |

The 7B knows its own difficulty as well as the 1.5B knows its own. Neither one knows
rescuability. Even if consulting the 7B were free, it would recover 1 of the oracle's 17
points.

## Why: both models see the same difficulty

*Exploratory, not preregistered.* On test, the 1.5B's predicted chance of being right and
the 7B's predicted chance of being right, both from the question alone, have a **Spearman
correlation of 0.91**. The two models rank questions by difficulty almost identically.
Rescuability is the gap between those two rankings, which is small and mostly noise. In the
outcomes: the 7B is right on 51% of the questions the 1.5B gets wrong and on 95% of those
it gets right. Its successes on the 1.5B's failures look, from the question, like its
failures.

## What the whole sequence shows

In this model pair, cooperation is worth about 17 reward points at λ = 0.3 in hindsight, and
none of it is reachable by a decision made before the 7B has answered:

| source of information for the decision | gain over never asking, test, λ = 0.3 |
|---|---|
| the question, E1's A1 | −0.1 |
| the attempt's logprobs, E1's S3 | +1.1 |
| GRPO on the 1.5B (wave 1) | about 0 on dev, where it learns never to hand off; test scoring pending |
| the 1.5B's hidden states, during or after its answer | −1.1 (best dev-chosen) |
| plus the 7B's read of the question, charged | −0.2 |
| plus the 7B's read of the question, free | +1.0 |
| hindsight | +16.8 |

The value lies in which questions the 7B can rescue. Both models' internal states encode
difficulty on a shared axis, not that difference. RL's collapse to never handing off at
λ = 0.3 and above is therefore close to the best any of these policies achieves. At
λ = 0.1, where handing off broadly pays, it is a real failure: 11 points below A1.
