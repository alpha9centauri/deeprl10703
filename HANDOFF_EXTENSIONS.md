# Extending the handoff track: what is worth running with a week left

Written 2026-12-01 against `10_703_Final_Project_Report__Just_Handoff_ (1).pdf`. Final
report is due Dec 8, so the budget is roughly five usable days on one A5000.

## 0. What I could and could not pull

**Nothing of the restart-mode work is in the repository.** `origin` is frozen at
commit `314d2260`, 2026-11-18, with no branches or pull requests since. The local
checkout has no file newer than Nov 18 either. Everything in Section 2.2 and 2.3 of the
draft, which is restart mode, R-immediate, the lambda sweeps, the held-out evaluation and
the loss diagnosis, exists only as prose in the PDF.

That matters for what follows: three of the five proposals below are pure reanalysis and
need no GPU, but they need Varun's per-question outputs, which we do not have. The ask is
small and is listed in part 5.

## 1. What the handoff track actually establishes

Compressed, because the proposals only make sense against it.

| | result |
|---|---|
| Continue mode fails | 7B finishes correctly on ~98% of questions the 1.5B got right, 37 to 48% when it got them wrong |
| Restart mode fixes it | 7B accuracy on handed-off MATH questions 31.3% to 51.3% |
| Warm-up alone | ties same-rate random; rescue-aware relabel (R-immediate) reaches +0.48 [-0.66, +1.60], not significant |
| GRPO on top | best checkpoint +2.25 [+1.20, +3.27] over same-rate random on 4,500 held-out MATH, Holm p = 0.0003 |
| but | a supervised router matches it at matched cost, +0.47 [-0.80, +1.73] |
| and | lambda does not control the handoff rate across a tenfold change |
| diagnosed | the four-token decision receives 0.39% of the gradient under the default token-level loss, 26.6% under per-sequence |
| and the fix overshoots | per-sequence at lr 2e-4: the action vanishes by step 4 at lambda = 0.1, and swings to 50 to 60 of 64 rollouts at lambda = 1.0 |
| noise | two lambda = 0.3 runs with identical settings gave +0.58 and +1.93, a spread as large as the whole lambda range |

**The distinctive asset is the credit-assignment result.** Everything else is a
competent application of known methods to a specific pair of models. "A rare, short,
high-stakes decision embedded in a long generation is invisible to the standard loss, and
giving it a fair share makes it unstable" is a general problem that applies to tool-use
gating, early exit, abstention and cascade routing. The draft diagnoses it and stops.

**The exposed flank is the supervised router.** As written, the paper's own control
matches the learned policy at equal cost, and the only claimed advantage is that the
policy decides before generating. That is a real advantage, but the paper does not test
it against the obvious cheap rival, which is a classifier that also decides before
generating. Until that runs, a reader can reasonably say the RL contributed nothing that
a probe on the same inputs would not.

## 2. The two experiments I would actually run

### Experiment A: the missing control (free, hours, do this first)

**Question.** In restart mode the decision is made from the question alone, before any
generation. So fit a classifier on the question alone and see whether it matches the
learned policy.

The paper's supervised router is *not* this control. It reads features from the
completed 1.5B answer, which is why it costs 1,921 units against the policy's 1,577.
A question-only probe sees exactly what the policy sees, costs nothing at inference, and
is a few minutes of scikit-learn.

**Setup.** Label each training question with the rescue outcome, 1 when the 1.5B is wrong
and the 7B is right, 0 otherwise. Features: the 1.5B's hidden state at the last prompt
token, or a sentence embedding of the question, or both. Fit logistic regression on
train, pick the threshold on dev to hit the policy's handoff rate exactly, evaluate once
on the same 4,500 MATH test questions with the same paired bootstrap and the same
same-rate random baseline.

**Why it is worth the hours.** It is decisive either way.

- If the probe matches +2.25, the honest headline changes to: *the gain came from the
  restart reframing and the rescue-aware labels, not from policy gradient, and a linear
  probe on the question recovers all of it.* That is a stronger and more useful paper
  than a marginal RL win, and it is the kind of negative result this team has already
  shown it will publish.
- If GRPO beats the probe, the paper has what it currently lacks: direct evidence that RL
  extracted something a supervised method on the same inputs could not. The +2.25 stops
  being contestable.

**Predict before running.** My guess is the probe lands within one point of the policy,
because the rescue label is mostly a difficulty signal and difficulty is legible from the
question. Write the prediction down first.

### Experiment B: finish the credit-assignment result (8 to 10 GPU-hours)

**Question.** Does lambda control the handoff rate once the decision has a fair share of
the gradient, and is there a learning rate at which that control is stable?

The draft has two points on this curve and they are the two extremes: 0.39% of the
gradient and nothing moves, 26.6% and it slams to an extreme. The missing experiment is
the middle, and the cheapest way to reach it is not a new loss but a smaller step.

**Setup.** Per-sequence aggregation, which is already implemented and already run.
Sweep learning rate {2e-5, 5e-5} by lambda {0.1, 1.0}, three seeds each, 50 steps, 2,048
cap, beta = 0.04. Twelve runs. At the draft's reported step time that is about 8 hours,
and the seeds come free with the design rather than as a separate study.

**Preregister these.**

1. At lr 5e-5 the final handoff rate separates by lambda by at least 10 points, in the
   direction that higher lambda means fewer handoffs.
2. That separation is larger than the spread across the three seeds within a lambda.
3. At lr 2e-5 under per-sequence aggregation, separation is smaller than at 5e-5 but
   still larger than under the token-level loss, where the draft measured none.
4. No run collapses to a degenerate policy, neither 0% nor above 80% handoff.

If 1 and 2 hold, the paper gains a positive result: **the cost weight does control the
decision, but only inside a window of gradient share, and the standard loss sits outside
that window.** That is a general claim about RL on rare decisions and it travels well
beyond this project.

If 1 fails, that is still publishable and arguably more interesting: the decision is
controlled by something other than the cost weight, and the per-sequence instability in
the draft was not a step-size artifact.

**Optional, if there is appetite for a small code change.** Replace the binary choice of
aggregation with a normalizer `|o_i|^p`, where p = 0 recovers the token-level loss and
p = 1 the per-sequence one. Sweeping p turns gradient share into a continuous axis and
makes the result a phase diagram rather than two points plus a middle. About five lines
in a custom loss. Better paper, more risk, and I would only do it if Experiment A comes
back fast.

## 3. Three free analyses that strengthen what is already written

These need no GPU. They need Varun's scored per-question outputs.

### 3a. A routing ceiling for the handoff track

The gateway section's strongest figure is the per-question ceiling, and the handoff track
has no equivalent. Build it: hand off exactly the rescue set, and separately hand off the
most rescuable questions at the policy's own rate of 33.6%, so the comparison is matched.

From the test marginals alone, 1.5B at 55.13% and 7B at 75.69%, the rescue rate is
somewhere between 20.6% and 44.9%, which is one join away from being exact. The
rate-matched ceiling is the number that says how much of the available gain the policy
captured. In the gateway section that framing turned a flat result into an explanation,
and it would do the same here.

It also unifies the paper. The gateway measured that 46% of MATH and 14% of GSM8K
questions are routing-sensitive across three workers. The rescue rate is the two-worker
version of exactly that quantity, and it predicts both the MATH gain and the GSM8K null
with one number instead of two separate hand-waves.

### 3b. Did the policy learn rescue, or just difficulty?

Handoff rate rises from about 9% at level 1 to about 46% at level 5, but the 7B solves
only 56.5% of what it receives at level 5, so a large share of those handoffs are wasted.
That is the signature of a policy that learned "hard" rather than "rescuable".

Cross-tabulate the policy's handoffs against the four cells of (1.5B right or wrong) by
(7B right or wrong), and report precision against the rescue set alongside two rivals
built from the same outputs: a difficulty-only rule and a 1.5B-confidence-only rule. If
the policy's precision is no better than the difficulty rule, say so. It explains the
level-5 waste, and it tells the reader what the +2.25 is made of.

### 3c. Decompose the gain, and check the baseline's construction

**One question worth settling before the paper goes out.** Is same-rate random routing
built from the *policy's own* non-handoff answers, or from the base 1.5B's? The draft says
"random routing built from the same test outputs", which reads as the former, but it is
load-bearing. The GRPO policy is LoRA-tuned and its self-answers are not the base model's.
If the baseline uses base-1.5B answers, then part of the +2.25 is the policy's self-answers
improving, not its routing, and the headline overstates the routing gain.

Either way, split the gain into the part from choosing which questions to hand off and the
part from the self-answers changing. If routing is the whole story, the paper is stronger
for having shown it. If it is not, better to find out now.

## 4. What I would not do

- **Adapting the 7B to handoffs.** Named as future work, correctly. There is no week-sized
  version of it.
- **A fresh lambda sweep at the default loss.** The draft already showed it does nothing,
  and the diagnosis explains why. Repeating it with seeds would only measure noise more
  precisely.
- **Chasing GSM8K.** Policies rarely hand off there and the gateway work already explains
  it: only 14% of questions are routing-sensitive. Measure the rescue rate (3a) and use it
  as the explanation rather than running more.
- **A two-stage policy with a separate decision head.** It would almost certainly work and
  it would almost certainly reduce to Experiment A's probe. Run A first; if the probe
  matches the policy, the separate head adds nothing the paper does not already know.

## 5. What to ask Varun for

Small, and it unblocks 3a, 3b, 3c and the evaluation half of Experiment A.

1. Scored per-question outputs on the 4,500-question MATH test split for **1.5B alone**
   and **7B alone**: question id, correctness, generated tokens.
2. The same for the **best checkpoint** (2,048 cap, lambda = 0.1, step 25) and for
   **R-immediate**, including the handoff flag per question.
3. The script that builds the same-rate random baseline, or one sentence on which
   self-answers it draws from.

With (1) alone, 3a is an afternoon. With (1) and (2), so are 3b and 3c.

## 6. If I had to pick one thing

**Experiment A.** It is hours, not days, it needs no GPU beyond what already ran, and it
decides what the paper's central claim is allowed to be. Everything else, including
Experiment B, reads differently depending on its answer.
