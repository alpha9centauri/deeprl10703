# Training a collaborator: the RL experiment

> **Superseded** by `experiments/rl_cooperation/EXPERIMENTS.md` (2026-12-01), which folds in E1's
> results and a revised set of research questions. Kept for the record.

Draft design, 2026-12-01. To be frozen as a preregistration before any training run.

## 1. The question

**Can RL train the 1.5B to be a better collaborator than imitating a hindsight oracle, and
does the gain come from *when* it hands off or from *what it passes on*?**

Collaboration here has two parts that the project has so far tested only one of:

- **Timing.** Hand off when the attempt is going badly, not before trying.
- **Hand-over.** Leave the partner something useful when handing off.

## 2. Why this needs RL and not supervised learning

The project's supervised warm-up imitates the hindsight-cheapest correct option. That oracle
already knows how every attempt ends, so it can express neither part of collaboration:

- **It never tries first.** In restart mode the 7B's outcome does not depend on when the
  handoff happens, so the cheapest correct handoff is always at token 0. "Try, then bail
  out if it is going badly" is never a label. Its value comes entirely from the policy's own
  uncertainty, which a hindsight oracle does not have.
- **It never writes for the partner.** No label says which partial attempt would help the
  7B. That depends on how a frozen partner reacts to text it has never seen.

Both are learnable only from the true reward with the policy facing its own uncertainty.
This is also why GRPO has not beaten a supervised router so far: restart-at-start made the
problem a one-step contextual bandit, where supervised learning on rescue labels is already
close to optimal. This design gives RL a problem where imitation cannot reach the optimum
by construction.

**There is something to learn.** Measured 2026-12-01 on the 1.5B's per-token logprobs over
MATH-500 (`results/scored/small-logprobs-math500.jsonl`, 5-fold logistic regression):

| tokens seen | AUC predicting the 1.5B's answer will be wrong [95% CI] |
|---|---|
| 32 | 0.551 [0.498, 0.603] |
| 128 | 0.688 [0.642, 0.734] |
| 256 | 0.748 [0.699, 0.793] |
| full answer | 0.871 [0.837, 0.901] |

Its own trajectory reveals failure by about 256 tokens, before 90% of answers end. Those 256
tokens cost about 8% of one 7B answer (256 against 3,062 weighted units on MATH dev). The
timing signal exists and is cheap.

## 3. Design at a glance

Two environments that differ in **one thing**: whether the partner sees the partial attempt.
The same starting policy and the same RL in both.

| | no RL (starting policy) | GRPO, 3 seeds |
|---|---|---|
| **Restart**: the 7B ignores the partial | control R0 | arm R |
| **Draft**: the 7B sees the partial as untrusted context | control D0 | arm D |

- **R minus R0** is what RL buys through timing alone.
- **D minus D0** is what RL buys through timing and hand-over together.
- **(D minus D0) minus (R minus R0)** is the interaction: **what RL learns about passing
  useful work to the partner.** This is the headline quantity.

A useful property: **a handoff at token 0 passes an empty draft, so it is identical in both
environments.** The environments diverge only on mid-solution handoffs, so the interaction
isolates the value of the partial work and nothing else.

## 4. The environments

One episode is one question.

- **Actions.** The 1.5B generates. At any line break it may emit `<HANDOFF>`, which ends its
  turn. Otherwise it answers itself.
- **Restart transition.** The 7B answers the question from scratch. Its outcome is
  independent of the partial, so it is a lookup into cached 7B answers and no 7B runs during
  training.
- **Draft transition.** The 7B is prompted with the question plus the partial, framed as
  untrusted: *"A colleague started this solution; it may contain errors. Use it if it helps,
  otherwise solve the problem yourself."* The partner is frozen and runs live, on the Modal
  7B worker the gateway already serves.
- **Reward**, identical in both:

  R = 1[final answer correct] − λ · (T_small + 5 · T_big) / C̄_big

  T counts output tokens and C̄_big = 2,210.64, as in every earlier phase. The 1.5B's draft
  tokens are charged at 1 each, so a long draft costs the policy. The 7B's extra input in
  draft mode is not charged under the project's output-only accounting, so report a
  sensitivity that charges input tokens too.

## 5. Training

- **Start policy for every arm:** R-immediate, Varun's rescue-aware warm-up. It is the same
  initialisation in both environments, so neither arm starts ahead.
- **Algorithm:** GRPO on LoRA from Varun's **fixed** script (`fix-rollout-logprobs`,
  `0a802be`). Nothing should run on the unfixed script.
- **λ and loss aggregation:** take them from Varun's fixed final5 rerun, which is testing
  exactly this right now. Freeze one λ and one `loss_type` before any arm trains, and use
  them in both arms. A design that changes λ between arms cannot attribute anything.
- **Exploration:** R-immediate only hands off at the start, so mid-solution handoffs are
  outside its support. Use the existing forced exploration (`--eps-start`, decaying to 0),
  **identically in both arms.** Forced handoffs are trained on as if the policy chose them,
  which is biased, the very question the midpoint report asked the TAs. **Because the bias
  is the same in both arms, it cancels in the interaction contrast**, though not in each
  arm's absolute gain. Report it that way.
- **Steps and checkpoints:** fixed in advance. Every earlier phase peaked early (step 25)
  and drifted back, so save at 25, 50 and 100 and **pick on dev, by a rule frozen in the
  preregistration**.
- **Seeds:** 3 per arm, minimum. final6 showed a single run can land anywhere from 0% to
  34% handoff.

## 6. Controls

Each one answers a specific objection:

| control | the objection it answers |
|---|---|
| R0 and D0, the start policy with no RL | "the environment, not the training, did it" |
| Same-rate random routing | "it just bought more 7B answers" |
| Confidence stopping rule: bail at the first checkpoint whose segment mean logprob is under a threshold fit on train | "a fixed threshold on the same signal does as well", which is exactly the gateway's confidence controller, reused |
| Question-only probe at the same handoff rate | "a supervised rule seeing the same inputs does as well" (at-start component only) |
| 1.5B alone, 7B alone | the frame |

The confidence stopping rule is the most important of these. It uses the same information
as the learned timing, without learning, so **if arm R cannot beat it, RL has not added
anything to timing.**

## 7. What to measure

**Primary.** MATH test accuracy and mean cost for every arm and control, as excess over
same-rate random. Then the three contrasts in section 3.

**Collaboration, the behaviour the training is meant to promote:**

- **Handoff timing.** Distribution of tokens written before handing off. The share of
  handoffs that are mid-solution is the simplest evidence that timing was learned.
- **Rescue precision.** The share of handoffs where the 1.5B would have failed and the 7B
  succeeds.
- **Draft uplift.** For each question handed off in draft mode: 7B success with the draft,
  minus 7B success restarting on the same question (cached). Split by whether the draft was
  heading the right way. **This is the direct measure of whether the partial helped the
  partner**, and the one that should rise over training in arm D.
- **What the drafts contain.** Length, whether they commit to a final answer, and a short
  hand-read sample. If arm D learns something, the reader should be able to see what.

## 8. Statistics

- **The unit for any RL claim is the training run.** 95% t-intervals across seeds, as in
  final6. Within-run paired bootstrap on questions (B = 10,000) is reported alongside it but
  cannot speak to seed variation.
- Holm correction across the preregistered primary contrasts.
- Every comparison paired on the same test questions.

## 9. Run first: two gates

1. **The timing gate: passed.** Section 2.
2. **The collaboration gate: about 1 hour on Modal.** Take the 1.5B's existing MATH dev
   answers, cut them at a line break near the midpoint, and have the 7B answer each in draft
   mode. Compare with the 7B's cached restart answers on the same questions, split by
   whether the 1.5B's full answer was right. If drafts never help and often anchor the 7B on
   wrong work, arm D's best policy is to avoid mid-solution handoffs, and the predicted
   interaction is zero or negative. That is still a result, but it changes what to
   preregister.

## 10. Predictions to commit before training (proposed)

1. Arm R learns to bail mid-solution: at least 15% of its test handoffs come after 128 or
   more tokens, against about 0% for R0.
2. Arm R beats R0 by +0.5 to +1.5 points of excess over random. The across-seed interval
   may include zero.
3. Arm R does **not** clearly beat the confidence stopping rule.
4. Draft uplift is near zero for D0, and rises under training in arm D.
5. The interaction is positive.

**What would change our minds.** If arm R never hands off mid-solution, the timing signal
in section 2 is not reachable by GRPO from this start. If draft uplift stays at zero, the
partner does not use the partial, and hand-over cannot be learned against a frozen 7B. Both
are reportable.

## 11. Who runs what, and when

The restart arm is close to what Varun's fixed rerun is already doing. **The natural split is
that Varun owns arm R and Cady owns arm D and the gates**, with one shared configuration
agreed in advance.

| date | step |
|---|---|
| Dec 1 to 2 | Collaboration gate on Modal; confidence stopping rule fit on train; freeze λ and loss from Varun's rerun; write the preregistration |
| Dec 2 to 3 | Draft environment: the rollout's handoff branch calls the Modal 7B worker instead of the lookup |
| Dec 3 to 5 | Arm D, 3 seeds, on Colab or Modal; arm R, 3 seeds, Varun |
| Dec 5 to 6 | Test evaluation. Restart-mode handoffs are lookups; draft-mode handoffs need live 7B calls, about 1,500 per policy |
| Dec 7 | Analysis and write-up |

**Compute.** Arm D is slower per step than arm R because every handoff calls the 7B. Budget
about 3 to 5 GPU-hours per arm D run, so 10 to 15 for three seeds, plus the partner's
Modal time.

**Needed from Varun:** the R-immediate adapter, the cached 7B answers for the training
pool, and his test-evaluation harness, so both arms are evaluated identically.

## 12. Risks

- **Forced exploration bias.** Cancels in the interaction, not in each arm. Stated.
- **The partner anchors on bad drafts.** Measured directly by the collaboration gate and by
  draft uplift split by draft quality.
- **100 GRPO steps may be too few to change what the 1.5B writes.** Timing can move in tens
  of steps. Content may not. A null on the hand-over half with a positive timing result is
  still a clean answer.
- **Seed variance.** Three seeds per arm is the minimum, not a comfortable number. If one arm
  must be cut short, cut steps, not seeds.
