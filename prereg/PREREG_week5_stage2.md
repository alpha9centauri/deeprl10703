# Week 5 stage 2 pre-registration: the budget curve, and drift sized properly

Written and committed **before any of these runs started**. Current time at writing:
**2026-11-18**. Nothing below is revised after seeing results; actuals go in
`tables/predictions_vs_actual_w5s2.csv` beside the predictions in
`prereg_week5_stage2_predictions.json`.

Two experiments, both on the frozen 100 stage 1 dev ids per dataset, following
`PROTOCOL.md` and stage 2 of `PLAN_gateway_midway.md`.

## Why these two, and why now

Stage 1 produced one apparent routing gain and one measurement that destroyed it.
The confidence controller beat always-small on MATH by 5.0 points [1.0, 10.0], and
then always-small run twice with identical flags differed from itself by 5.0 points
[1.0, 10.0]. One replicate pair cannot tell us whether that was a bad draw or the
normal size of drift on this stack, and every number in the midpoint depends on
which it is.

Separately, the clearest thing stage 1 found was not about the controller at all:
the 2,048-unit cap inverts the ordering of the three workers on MATH, turning the
7B into the worst single worker because it is cut off on 64 of 100 questions. That
is a claim about one budget. A curve turns it into a claim about budgets.

## Experiment A: drift across the condition set

Re-run all eight stage 1 MATH conditions with identical flags, same ids, same seed.
Two already exist (`small`, `conf3`), so six are new: `medium`, `large`, `gw2`,
`gw3`, `gw3-initial`, `conf2`.

The point is not any single difference. It is the **distribution** of
policy-versus-itself differences across eight policies, which is what sizes the
floor that PROTOCOL.md rule 7 now imposes.

### Predictions

1. **Mean absolute accuracy difference across the eight pairs: 2.5 points.**
   Interval I would be surprised to fall outside: 1.5 to 4.0.
2. **Largest single absolute difference: 6 points.** Surprised outside 4 to 9.
3. **Two of the eight pairs show a difference the paired bootstrap calls resolved
   at 0.05.** Surprised outside 1 to 4. These are false positives by construction,
   since each pair is one policy against itself, and counting them is the point.
4. **Fixed-worker conditions drift more in cost than checkpoint conditions do.**
   Stage 1 saw always-small move 648 to 604 while conf3 held at 782 exactly. If
   that holds it means the checkpoint structure pins total spend while leaving the
   answers free to move, which is a different failure mode from noisy spend.
   Predicted direction only, no magnitude.
5. **Flipped answers stay in single digits per pair**, 3 to 8 of 100, so the
   mechanism stays "a few questions change" rather than wholesale divergence.

Prediction 3 is the one that matters. If it comes in at 0 the stage 1 replicate was
an unlucky draw and the n=100 results are more trustworthy than I have been saying.
If it comes in at 2 or more, no margin at this n is a finding without replication,
and the midpoint has to say so.

## Experiment B: the budget curve

The same five conditions at budgets **1,024** and **4,096** on both datasets,
joining the 2,048 points we already have: three standalone workers, `gw3` (Laya),
`conf3` (confidence). Everything else fixed: checkpoint 256, seed 10703, same ids.

**One rule worth stating, because it shapes the top of the curve.** `max_tokens`
stays 2,048 and the context stays 4,096, as in every run since Week 1. Those are
generation rules, not budget, and stage 2 is registered as a sweep under fixed
rules. So at budget 4,096 the 1.5B and 3B are bound by the token cap and not by the
budget: the 1.5B can emit at most 2,048 tokens for 2,048 units, half the budget it
is given. **The 4,096 point is therefore mostly a test of the 7B**, which at 5 units
a token can use 819 tokens there against 409 at 2,048. The curve saturates for the
cheap workers by construction and the report must not read that as a finding.

Per-question token allowances, for reading the predictions:

| budget | 1.5B | 3B | 7B |
|---|---|---|---|
| 1,024 | 1,024 | 512 | 204 |
| 2,048 | 2,048 (token cap) | 1,024 | 409 |
| 4,096 | 2,048 (token cap) | 2,048 (token cap) | 819 |

Mean uncapped generation length is about 610 tokens on MATH and about 300 on GSM8K,
which is what the predictions below are reasoned from.

### Predictions, MATH

Accuracy at each budget. Stage 1 actuals at 2,048 are given for reference and are
not predictions.

| condition | 1,024 | 2,048 (actual) | 4,096 |
|---|---|---|---|
| 1.5B | 52 | 58.0 | 63 |
| 3B | 55 | 72.0 | 74 |
| 7B | 18 | 45.0 | 74 |
| gw3 (Laya) | 54 | 60.0 | 62 |
| conf3 | 54 | 63.0 | 64 |

6. **The ordering re-inverts by 4,096.** 7B and 3B both above the 1.5B, matching
   the uncapped dev table, where the three read 63.3 / 73.3 / 81.1. At 1,024 the
   inversion is worse than at 2,048, with the 7B under 25.
7. **The 7B is the steepest curve by far**, gaining more than 50 points from 1,024
   to 4,096 while the 1.5B gains under 15. It is the only worker whose budget
   constraint is the binding one across the whole range.
8. **The controller's edge over always-small is non-monotone in budget, and largest
   at 2,048.** At 1,024 escalating costs 2 units a token against a 1,024-unit
   allowance, so escalation is close to unaffordable and conf3 should collapse to
   within 2 points of always-small. At 4,096 the expensive workers are good enough
   that choosing one up front beats routing to it late. **If this holds, the honest
   framing of the whole gateway result is that routing under a budget is useful in a
   window, not in general**, and the window is where the cheap worker can finish and
   the expensive one cannot.
9. **No condition beats always-3B at any budget on MATH**, since always-3B reads
   72.0 at 2,048 and is predicted at 74 by 4,096, close to its uncapped 73.3.
10. **At 4,096 at least one gateway condition leaves the registered blind cost
    range**, because the blind frontier is built from the standalone costs at that
    budget and the controller spends between them. An equal-cost comparison may be
    unavailable there, and that is a reporting limit rather than a result.

### Predictions, GSM8K

| condition | 1,024 | 2,048 (actual) | 4,096 |
|---|---|---|---|
| 1.5B | 87 | 88.0 | 88 |
| 3B | 90 | 93.0 | 94 |
| 7B | 48 | 89.0 | 94 |
| gw3 (Laya) | 86 | 87.0 | 87 |
| conf3 | 88 | 90.0 | 90 |

11. **GSM8K shows the inversion only at 1,024**, where the 7B's 204 tokens fall
    below its ~300-token mean and it collapses below 55, while the 1.5B barely
    moves because 1,024 tokens is already past its needs.
12. **GSM8K resolves no pair at any budget**, as at 2,048, because 82% of its
    questions are answered identically by all three workers. Predicted so that a
    null is on the record rather than discovered later.

## What would change our minds

- Prediction 3 at 0 of 8: n=100 is more usable than stage 1 suggested, and the
  conf3 margin deserves a direct re-test rather than a caveat.
- Prediction 8 wrong in the direction of monotone improvement with budget: the
  controller's value is not a budget-window effect and the search should move to
  better signals rather than better operating points.
- Prediction 6 failing, with the 7B still worst at 4,096: the cap is not what is
  hurting it, something in the checkpoint or continuation path is, and that is a
  bug hunt rather than a finding.

## Accounting and reporting

Every run uses the budgeted gateway scope, `weighted emitted worker tokens;
excludes controller, prefill, and loading`. Each budget is its own comparison batch:
the blind control is built from the standalone runs at that budget and is never
mixed across budgets, which `gateway_compare.py` now enforces by refusing duplicate
standalone workers. Cross-budget and cross-replicate differences are reported as
curves and drift, never as equal-cost comparisons.
