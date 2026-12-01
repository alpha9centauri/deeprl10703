# The RL research program, from first principles

> **Superseded** by `experiments/rl_cooperation/EXPERIMENTS.md` (2026-12-01), which folds in E1's
> results and a revised set of research questions. Kept for the record.

2026-12-01. A step back from any one teammate's setup: what the project is trying to show,
which RL questions follow from it, and the experiments that would answer them.

## 1. The research problem

From the proposal: a small and a large model working as a team under a compute budget,
where the small model solves what it can and asks for help when it is likely to fail. The
question the project set itself is **whether that cooperation can be learned from a
cost-aware reward, rather than engineered with rules or copied from a hindsight oracle,
and under which budgets and difficulties it pays.**

That is an RL problem in its native form:

- **Agent.** The small model, with one extra action: ask for help.
- **Partner.** The large model, part of the environment, frozen unless stated otherwise.
- **Reward.** R = 1[correct] − λ · (weighted cost) / C̄. It is sparse, terminal, and
  trades accuracy against compute.

## 2. What is established, independent of any training run

These are evaluation results. None depends on the GRPO training code, so none is
affected by the importance-sampling bug.

| fact | evidence |
|---|---|
| The prize is real | Per-question oracle: MATH dev 82.9% with a 7B rescuer, against 63.3% for the 1.5B alone |
| Many handoffs are wasted | 17.1% of MATH dev questions are failed by both models |
| A cheaper partner covers most rescues | The 3B rescues 61% of what the 7B rescues on MATH, at 36% of the cost per rescue |
| Continuing a partial inherits its mistakes | 7B accuracy on handed-off MATH questions: 31.3% continuing, 51.3% restarting |
| Prompting does not create the behaviour | 1 handoff in 7,973 questions |
| The attempt carries a failure signal | On MATH-500 the 1.5B's own logprobs predict failure at AUC 0.551 after 32 tokens, 0.748 after 256 |
| Routing only matters on a subset | 46% of MATH questions are routing-sensitive, against 14% of GSM8K |

**What is not established:** whether RL can learn any part of cooperation. Every training
result predates the fix, so how λ, the loss aggregation and the training steps behave is
open.

## 3. Cooperation, decomposed

What the small model controls, and the RL concept each part is an instance of:

| part | the decision | RL concept |
|---|---|---|
| **Whether** | how often to ask, at a given price | constrained optimisation; whether λ controls the policy |
| **When** | ask at the start, or try first and give up if failing | optimal stopping; value of information |
| **What** | what to leave the partner when handing off | learning to communicate with a fixed partner |
| **Who** | the 3B or the 7B | action selection under cost |
| **Together** | does the partner adapt too | cooperative multi-agent RL |

Two cross-cutting RL difficulties sit underneath all of them. **Exploration**: the action is
rare, so it is never tried without help. **Credit assignment**: one decision token sits
inside hundreds of answer tokens.

## 4. The research questions

Each comes with whether RL has a structural advantage over supervised learning. Where it
does not, the question is still worth asking, but the honest comparison is against a
supervised baseline.

**RQ1. Controllability: does the price control the behaviour?**
Raising λ should lower the handoff rate and trace an accuracy-cost frontier. If it does not,
the reward is not shaping the policy and nothing downstream can be interpreted. A
constrained formulation, maximising accuracy subject to a cost budget with λ learned by dual
ascent, should hit a chosen budget directly.
*RL advantage:* none structurally for an at-start decision, where a supervised classifier
can trace a frontier too. This is the instrument check the rest depends on.

**RQ2. Timing: can RL learn when to give up?**
Try first, keep going if the attempt looks right, hand off when it starts failing.
*RL advantage:* structural. A hindsight oracle always hands off at token 0, because it already
knows the attempt will fail, so imitation can never express "try, then give up". The value
of trying exists only under the policy's own uncertainty.

**RQ3. Where should the decision live?**
As a token the language model emits, trained end to end, or as a separate decision policy
on the model's internal state? The token version faces credit assignment: one token among
hundreds. The factored version does not, but it is a different architecture.
*RL advantage:* this is a question about RL itself, about how to optimise a rare decision.

**RQ4. Hand-over: can RL make the partial attempt useful to the partner?**
If the partner sees the attempt, the small model can learn to write in a way that helps it.
*RL advantage:* structural. No label says which partial would help a frozen partner.

**RQ5. Co-adaptation: does training the partner too beat a frozen partner?**
The proposal's headline question: training the team versus combining parts trained
separately.
*RL advantage:* structural, multi-agent. It is also the most expensive question by far.

**Conditions** apply to all five rather than being a separate question: stratify every
result by MATH difficulty level, and by budget where a budget applies.

## 5. The experiments: a ladder, one change per rung

Each rung adds exactly one thing to the one below it, so a failure can be located. The
lower rungs also set the target the upper ones are measured against.

### E1. The decision with a frozen model (RQ1, RQ2)

The cheapest rung, and the one that tells everything above it what is achievable.

**Environment, cached once.** For each training question, sample K = 8 trajectories from the
frozen 1.5B with per-token logprobs, recording correctness and length. Record the 7B's
restart answer, correct or not and its length. Because the generator is frozen and restart
makes the 7B independent of the partial, **this cache is the exact environment**: no model
runs during training.

**E1a, the at-start decision (RQ1).** One decision per question from question-only features:
the 1.5B's hidden state at the last prompt token.
- Policy: a small network trained by REINFORCE with a baseline at fixed λ over a sweep, and
  by **Lagrangian dual ascent** toward fixed cost budgets.
- Baseline: a supervised cost-sensitive classifier on the same features, which has full
  information and so should match or beat RL here.
- Measure: handoff rate against λ; how close the Lagrangian gets to its target budget; the
  frontier against the supervised one and against same-rate random.

**E1b, optimal stopping (RQ2).** At every checkpoint (every 64 tokens, or at line breaks)
the policy sees features of the attempt so far, such as running mean and min logprob,
recent-window mean and tokens spent, and chooses continue or hand off.
- Policies: REINFORCE or PPO on a stopping head; **fitted Q-iteration** on the cached
  trajectories, the dynamic-programming answer to the same problem.
- Baselines: the best at-start policy from E1a; a **fixed threshold on running logprob**,
  which is the gateway's confidence controller reused; a myopic supervised failure
  predictor with a threshold; 1.5B alone, 7B alone, same-rate random; and the hindsight
  oracle as a ceiling.
- Measure: the frontier, the distribution of handoff times, and **the value of trying first**:
  the gap at matched cost between the best stopping policy and the best at-start policy. No
  experiment in the project has measured that number yet.

**What makes it worth running either way.** If learned stopping beats at-start decisions at
matched cost, timing has value that imitation cannot reach. If a fixed threshold matches the
learned policies, a rule suffices, which is honest and useful. If nothing beats at-start,
trying first is not worth its cost for this pair of models, and the project's at-start design
was right all along.

**Cost.** One generation pass: 4,000 train and dev questions × 8 samples of the 1.5B, about
20M tokens, roughly an hour on a Colab A100 or Modal. The 7B on the 2,500 train questions,
about 20 minutes; the dev answers already exist locally. Everything after that is CPU, so
**many seeds are cheap**, which no LM-level experiment can offer.

### E2. The decision inside the model (RQ3)

Train the 1.5B itself with GRPO to emit the handoff token, on the fixed script, with the same
reward and λ values as E1. First at the start only, then with mid-solution handoffs allowed.

- **Target:** E1's best policy using the same information. E1 tells E2 how good the decision
  can be.
- **Measure:** how much of E1's frontier the end-to-end model reaches; whether λ controls it;
  whether loss aggregation matters, now on a correct gradient.
- **Reading:** if E1 finds value and E2 cannot capture it, the shortfall is in-token credit
  assignment, not the signal. That localisation is a result in itself.

Exploration needs a start policy that already hands off. Options: a supervised warm-up on
rescue labels, or distilling E1's policy into the model, which is a way of using E1 directly.
The choice is open and should be made deliberately, not inherited.

**Cost:** about 2 to 3 GPU-hours per run; with 3 seeds and 2 or 3 settings, 12 to 25.

### E3. Hand-over to a frozen partner (RQ4)

The 2×2 in `RL_EXPERIMENT_DESIGN.md`: restart against draft mode, with and without RL. The
interaction isolates what RL learns about passing useful work. A handoff at token 0 passes an
empty draft and is identical in both modes, so the two differ only on mid-solution handoffs.
That makes E3 depend on E1b: if trying first has no value, mid-solution handoffs are rare and
there is little hand-over to learn.

That document's specific choices, starting from R-immediate and freezing λ from another run,
**are open again**. Make them from E1 and E2, not from earlier training.

**Gate first:** does a draft ever help the 7B, or does it only anchor it? About an hour on
Modal, using existing 1.5B answers.

**Cost:** 10 to 15 GPU-hours for 3 seeds, plus the live partner's Modal time.

### E4. Co-adaptation (RQ5), stated, probably not run

Make the partner trainable and alternate rounds. Use the **3B as partner** rather than the
7B: it covers most of the 7B's rescues, and a 3B LoRA trains on one GPU. It answers the
proposal's headline question and is the obvious future work. A week is not enough to do it
properly, and it should be written up as the next step rather than run badly.

## 6. Order, and what fits before Dec 8

| rung | answers | cost | depends on |
|---|---|---|---|
| E1 | RQ1, RQ2 | about 1.5 GPU-hours, then CPU | nothing |
| E2 | RQ3 | 12 to 25 GPU-hours | E1 for its target |
| E3 | RQ4 | 10 to 15 GPU-hours plus partner | E1b for whether timing matters |
| E4 | RQ5 | large | E3 |

**Recommendation: E1 first, now.** It needs nobody else's artefacts, runs on Colab or Modal
in about an hour, and gives RQ1 and RQ2 real answers with RL-trained policies and many seeds.
It also produces the target and the go or no-go for everything above it. Then E2 or E3,
whichever E1 says is better motivated. E4 goes in the report as the next step.

**Data throughout:** MATH train for training and caching, dev for every selection, test
(4,500) once at the end with tests fixed in advance. GSM8K is kept as the control where
routing should not matter, since only 14% of its questions are routing-sensitive.
