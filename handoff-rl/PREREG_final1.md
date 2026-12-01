# Final phase part 1 — rescue-aware warm-up labels

Committed **before any GPU run**. Time at writing: **2026-11-24 04:45 PST**.
Earlier: `PREREG.md`, `PREREG_week2.md`, `PREREG_week2b.md`, `PREREG_selfroute.md`,
`PREREG_main1.md`, `PREREG_restart.md`.

## The diagnosis this fixes

E2's labels taught *"hand off when I would fail"*. With restart-on-handoff that
only ties same-rate random routing (65.50 vs 65.53 on MATH), because the questions
it flags are hard for **both** models: the 7B solves 51.3% of them against its
81.7% average. What is wanted is *"hand off when I would fail **and the 7B can
solve it from scratch**"*. These labels say exactly that.

## Labels (CPU, on the saved E1 warm-up subset)

**R-immediate** — small correct -> its full answer; small wrong **and** 7B correct
-> `<HANDOFF>` with no prefix; small wrong **and** 7B wrong -> its full answer
(handing off would spend 7B tokens and still be wrong).
**R-early** — identical, except the handoff target is the small answer cut at 25%
(Week 1 cut rule) then `<HANDOFF>`.

Note no question is dropped now: an unrescuable question is a *negative* example
of handing off rather than a discarded one, which is itself part of the fix.

## Evaluation: restart mode

A handoff is answered by the saved 7B big-alone answer for that question.
`cost = small tokens before the marker x 1 + 7B big-alone tokens x 5`. All 1,000
DEV questions per dataset already have a saved big-alone answer, so I expect **0**
to need generating.

## Predicted label counts

| Dataset | no handoff | handoff (rescuable) | handoff share |
|---|---|---|---|
| GSM8K | ~1,804 | ~196 | 9.8% |
| MATH | ~1,460 | ~540 | 27.0% |

## Predicted step-4 table

### MATH DEV (1,000)

| System | Handoff | Accuracy | Mean cost | % of 7B alone |
|---|---|---|---|---|
| 1.5B alone | 0% | 63.40 | 608 | 19.5 |
| 7B alone | 100% | 81.70 | 3117 | 100 |
| same-rate random @11.5% | 11.5% | 65.5 | 967 | 31.0 |
| same-rate random @13% | 13% | 65.8 | 1014 | 32.5 |
| E2-restart | 11.5% | 65.50 | 1082 | 34.7 |
| **R-immediate** | **13%** | **67.5** | **995** | 31.9 |
| **R-early** | **13%** | **67.0** | **1015** | 32.6 |

### GSM8K DEV (1,000)

| System | Handoff | Accuracy | Mean cost | % of 7B alone |
|---|---|---|---|---|
| 1.5B alone | 0% | 86.20 | 293 | 20.3 |
| 7B alone | 100% | 95.50 | 1445 | 100 |
| same-rate random @3% | 3% | 86.5 | 336 | 23.3 |
| E2-restart | 0.7% | 87.30 | 311 | 21.5 |
| R-immediate | 3% | 87.5 | 327 | 22.6 |
| R-early | 3% | 87.4 | 338 | 23.4 |

### Routing quality

| Model | share of handoffs rescuable | P(h \| rescuable) | P(h \| not) |
|---|---|---|---|
| E2-restart, MATH | 51% | 18% | 9% |
| R-immediate, MATH | **62%** | 24% | 7% |
| R-early, MATH | 60% | 23% | 7% |

## Why I predict R-immediate can finally beat random

Two reasons, one about selection and one about cost.

**Selection.** Random routing at rate r gains `r x (7B acc - 1.5B acc)` = r x 18.3
points on MATH. A rescue-aware router gains `r x P(rescuable | handoff)` x 100,
because on a rescued question the answer flips from wrong to right. Even at the
modest 62% rescue share I predict, that is r x 62 against r x 18.3.

**Cost.** This is the part I think is underrated. R-immediate emits the marker
with **no prefix**, so a routed question costs ~3 small tokens instead of a full
~620-token answer. Same-rate random pays the full small answer on *every*
question. So R-immediate should be *cheaper* than same-rate random at the same
rate, not just more accurate. R-early gives that up to buy a better decision, and
I expect it to be the worse trade.

The risk is that the model simply will not fire. E2 fired at 41% of its MATH label
share and at only 6% of its GSM8K label share. If that ratio holds, R-immediate
fires ~11-13% on MATH and ~1% on GSM8K, which is why I predict GSM8K stays
unresolvable.

## Success test

> On MATH dev, at least one new warm-up beats same-rate random routing in accuracy
> at equal or lower cost, with the accuracy CI excluding zero.

**Predicted: PASS, via R-immediate.** Predicted margin about +1.7 points at about
20 lower cost. I am moderately confident on the direction and much less so on
whether the CI clears zero: the whole effect lives in ~130 routed questions, and
the restart test taught me that I over-estimate how well the 7B does on a selected
subset. If the rescue share comes in near 51% rather than 62%, this ties again.

## What would make me doubt the result

- A handoff rate near 0% on both datasets: the labels did not take, and nothing is
  measurable.
- A rescue share at or below E2's 51%: the new labels taught nothing new, and any
  accuracy gain is coming from the rate change alone.
- R-immediate costing *more* than same-rate random: the no-prefix saving is the
  mechanical part of the prediction, so if that fails I have the cost model wrong.

---

# Amendment, 2026-11-24 05:26 PST

Committed **before the retrain runs**. Nothing above is edited.

## R-immediate failed the epoch-1 safeguard; retraining with 3x upsampling

| Variant | Holdout handoff rate after epoch 1 | Required (>= half the 15.65% label share) | Result |
|---|---|---|---|
| R-immediate | **2.04%** | 7.82% | **FAIL — training stopped** |
| R-early | **41.33%** | 7.82% | PASS — ran both epochs |

Per the pre-registered safeguard, R-immediate is retrained from scratch with every
handoff example repeated **3x**. R-early is unaffected and its first run stands.

## Why I think these two diverged so sharply

The only difference between the variants is what the handoff target looks like.
R-immediate's target is the bare marker: a single token emitted immediately after
the prompt, with no preceding reasoning. R-early's is a 25% prefix of the model's
own answer followed by the marker.

For R-immediate the model must decide to hand off *before writing anything*,
against 84% of training examples that begin generating a solution — the first
emitted token has to differ, and the gradient from 553 such examples is swamped.
R-early only has to learn to *stop and emit the marker* a little way in, which is
a far easier edit to its existing behaviour, and it fires readily — at 41%, well
above its 15.65% label share, i.e. it over-fires.

This is worth recording because it is a finding about the label format, not about
the rescue-aware idea: the same labels under two target formats produce a model
that almost never hands off and one that hands off too much.

## What this does to the predictions above

The original predictions assumed R-immediate would fire at ~13% on MATH and be
the better variant, largely because its no-prefix handoffs are nearly free on the
small side. With upsampling I now expect it to fire, but at a rate I cannot
predict well from a 3x reweighting; and R-early's 41% holdout rate suggests its
DEV handoff rate will land well above the 13% I predicted, which will raise both
its accuracy and its cost. I am leaving the original numbers as written and will
report them against actuals unchanged.
