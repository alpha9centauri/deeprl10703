# Restart-on-handoff test — pre-registration

Committed **before computing anything**. Time at writing: **2026-11-18 16:25 PST**.
No training, no new generation: every handed-off question already has a saved
big-alone answer on the same DEV question, so this is a pure re-analysis of
outputs already on disk (0 questions need regenerating).

## The question

E2 hands off on the right questions — on MATH it hands off 3.8x more often when
the small model would be wrong — but **95% of handoffs are mid-solution**, and the
7B then continues from a prefix that may already contain the mistake. E2-continue
scores 63.90% against small-alone's 63.40%, i.e. it captures almost none of the
available gain. Does discarding the prefix and letting the 7B solve from scratch
recover it?

## Construction

For each of the 1,000 DEV questions per dataset:
- **continue** (what we have): as already scored.
- **restart**: no handoff -> keep the small model's answer unchanged. Handoff ->
  substitute the saved **big-alone** answer for that same question.
  `cost = small tokens before the handoff x 1 + big-alone tokens x 5`.

Note the asymmetry this creates against same-rate random routing: restart pays
only the *prefix* on handed-off questions, where random pays a full small answer
on every question — but restart routes **harder** questions, on which the 7B
writes longer solutions. Which effect wins is the thing being measured.

## Predicted numbers

### MATH (the dataset that matters; GSM8K has only 7 handoffs)

Decomposition I am predicting from: of the 115 MATH handoffs, 79 are questions the
small model got wrong and 36 are ones it got right (that is what P(h|wrong)=21.58%
of 366 and P(h|right)=5.68% of 634 imply). So small-alone accuracy on the
handed-off set is about **31%**, and the headroom there is large.

| Quantity | Predicted |
|---|---|
| E2-restart accuracy | **67.0** |
| E2-restart mean cost | **1,030** |
| E2-restart accuracy on the 115 handed-off questions | **73** |
| E2-continue accuracy on those same 115 | **45** |
| same-rate random (r=11.5%) accuracy | 65.5 |
| same-rate random mean cost | 967 |
| E3-200-restart accuracy | 66.5 |
| E3-200-restart mean cost | 1,010 |

### GSM8K

Only 7 of 1,000 questions hand off, so restart and continue must be nearly
identical: predicted accuracy **87.3** (continue is 87.20) and cost **309**.
Nothing about this dataset can be resolved at that handoff rate.

## Success test

> On MATH, E2-restart is more accurate than same-rate random routing at equal or
> lower cost, with the accuracy CI excluding zero.

I read "equal or lower cost" as the cost difference not being significantly
positive, i.e. its CI includes zero or lies below it.

**Predicted outcome: FAIL, on the cost leg.** I expect restart to be clearly more
accurate than continue — that is the whole point and the headroom is real — but
against *random* I expect roughly **+1.5 accuracy points at about +60 cost**.
Restart saves on the small side (it pays a prefix, not a full answer, on 11.5% of
questions) but loses more on the big side, because the questions it routes are
harder than random ones and the 7B writes longer solutions on them. A +60 cost
difference on a base near 1,000 is likely to be significant with n=1,000, which
fails the "equal or lower cost" condition even if the accuracy gain holds.

I am genuinely unsure about the accuracy CI: +1.5 points with only 115 questions
differing between the two systems may or may not exclude zero.

## What would make me doubt the result

- Restart accuracy below continue: substituting a from-scratch 7B answer for a
  continuation should not hurt, and if it does, the big-alone answers are being
  joined to the wrong questions.
- Restart cost below small-alone cost: impossible, since restart pays the small
  model on every question plus the 7B on 11.5% of them.
- A GSM8K difference that looks significant: with 7 handoffs it cannot be.
