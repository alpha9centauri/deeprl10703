# Deep RL preregistration: E2, E3, E4, E5 and E6

Committed **before E3's data was generated and before any training run.** Written
2026-12-01. Nothing below is revised after seeing results. Predictions are in
`deep_predictions.json`; actuals go beside them. The questions and their motivation are in
`EXPERIMENTS.md`.

## Shared protocol

**Data.** The Week 5 MATH splits, as in E1. Train is split once, by a permutation with
seed 20261202, into a **warm-up subset of 1,000** questions and an **RL prompt pool of
1,500**. The two never overlap, so no policy is trained by RL on questions it was
imitation-trained on. Dev (1,500) is used for every selection. Test (4,500) is used once.

**Partner.** For restart handoffs, the 7B's greedy answer from E1's cache, so the outcome
is a lookup. E3 and E4b use live 7B generation.

**Training.** GRPO through the importance-sampling-fixed rollout (`fix-rollout-logprobs`,
`0a802be`), vendored into this folder. Settings:

| setting | value |
|---|---|
| LoRA | rank 16, continued from the arm's warm start |
| batch | 8 prompts × 8 generations per step |
| temperature | 0.9 |
| max completion | 2,048 tokens |
| β (KL) | 0.04 |
| steps | 100, checkpoints at 25, 50 and 100 |
| seeds | 0, 1 and 2 for every arm |

**Learning rate.** One pilot picks it before any arm trains: V1 at λ = 0.3, seed 0, 25 steps,
at 1e-4 and at 2e-5. **1e-4 is used unless that pilot trips the collapse guard**, in which
case 2e-5 is. The collapse guard is a mean completion length under 50 tokens, or rollout
accuracy under 0.4, for 10 consecutive steps. Pilot runs belong to no test.

**Warm starts**, LoRA rank 16, 2 epochs, lr 1e-4, Varun's warm-up trainer vendored:

| | targets on the warm-up subset |
|---|---|
| **W_R** | The marker alone where E1's cache has the 1.5B wrong and the 7B right; otherwise the 1.5B's own greedy answer |
| **W_S** | E1's stopping policy S3 at λ = 0.3, distilled: where S3 hands off at token t, the 1.5B's answer up to the last line break at or before t, then the marker; at t = 0 the marker alone; where S3 never hands off, the full answer |
| **W_0** | The 1.5B's own greedy answer on every question. The same SFT exposure as W_R, without handoffs |

**Checkpoint selection.** On dev: the checkpoint with the highest dev reward at the arm's
λ. E6a uses its final checkpoint, since what is tested is where the dual settles.

**Evaluation.** Greedy decoding on dev for selection and on test once. A handoff is scored
against E1's cached 7B answer.

**Statistics.** The training run is the unit: across-seed mean with a 95% t-interval
(2 degrees of freedom). Within-run paired bootstrap over questions (B = 10,000, seed
20261202) is reported alongside. Holm correction within each experiment's primary family.

**Reference points from E1, MATH dev**, used by the predictions:

| λ | 0.1 | 0.3 | 1.0 |
|---|---|---|---|
| A1 handoff rate (the best question-only policy) | 70.1% | 30.9% | 0.0% |
| oracle handoff rate | 21.3% | 21.3% | 14.2% |

**The oracle's rate barely moves with λ**: with hindsight you hand off on the rescuable
questions at any price. A policy that cannot see the future should move far more, and A1
does. **So rate tracking is measured against A1, not the oracle.**

---

## E2. Can GRPO learn the decision? Credit assignment

**Warm start** W_R. **Handoff** at the start only, restart.

**Arms.**

| arm | loss | λ |
|---|---|---|
| V1 | TRL default `loss_type="dapo"`, a token mean | 0.1, 1.0 |
| V2 | `loss_type="grpo"`, a per-sequence mean | 0.1, 0.3, 1.0 |
| V3 | decoupled decision credit, defined below | 0.1, 0.3, 1.0 |

**V3, decoupled decision credit.** The loss is the sum of two terms:

- **Decision term.** Over each completion's decision tokens: its first token, and every
  marker token if it handed off. Advantage is GRPO's usual group-normalized reward over all
  8 completions of the prompt. The term is averaged per sequence first, so every
  completion's decision counts equally whatever its length.
- **Answer term.** Over the remaining tokens of self-answers. Advantage is the reward
  normalized among the self-answers in the group only, and zero when the group has fewer
  than two. Averaged over tokens.

So "was handing off right?" is judged against all 8 completions, and "was this answer
good?" only against the other answers. The KL term is unchanged.

**Primary tests, Holm across the three variants.**

- **H2.1 to H2.3, rate tracking.** For each variant, the dev handoff rate at λ = 0.1 is
  higher than at λ = 1.0. Welch t-test across the 3 + 3 runs.

**Secondary.**
- The learned rate against A1's at each λ, and the ratio of the learned swing from
  λ = 0.1 to 1.0 to A1's swing of 70 points.
- Test-reward regret against A1, which is what was learnable, and against the oracle, which
  is the ceiling.
- Spread across seeds of rate and reward.
- The decision's share of the gradient, from logged batches with correct importance
  weights.

---

## E3. Restart or continue, and when

No training. MATH dev.

**Prefixes.** The 1.5B's greedy answer from E1's cache, cut at the last line break at or
before 128, 256 and 512 tokens. Only answers still running past the cut are used.

**Three handoffs**, the 7B greedy with 2,048 new tokens:

| mode | the 7B is given |
|---|---|
| restart | the question alone (E1's cache) |
| continue | the question, with the partial placed as the start of its own answer, which it continues. The answer scored is the partial plus the continuation |
| draft | the question, followed by: "A colleague started this solution; it may contain errors. Use it if it helps, otherwise solve the problem yourself." and the partial, then the usual instruction |

**Primary tests, Holm across the three, all paired on the same prefixes.**

- **H3.1** Where the 1.5B's full answer was wrong, restart is more accurate than continue.
- **H3.2** Where the 1.5B's full answer was right, continue spends fewer 7B tokens than
  restart.
- **H3.3** Where the 1.5B's full answer was wrong, draft is more accurate than continue.

**Secondary.** Accuracy and tokens by mode, cut and prefix quality. The per-question best
mode. E1's stopping policy, extended with a second handoff action and solved by dynamic
programming on this cache.

---

## E4. Can GRPO learn when to hand off?

**E4a, restart only.** Warm start W_S. Handoff allowed anywhere in the answer. λ = 0.3.
Arms: V2 and V3, 3 seeds each.

**Primary test.**

- **H4** At λ = 0.3, the better of E4a's two variants (chosen on dev) earns more test
  reward than E2's start-only policy with the same variant at λ = 0.3. Across-seed
  t-interval, plus paired bootstrap on seed-averaged per-question reward.

**Secondary.** The distribution of handoff times against S3's. The share of handoffs
mid-solution, from warm start to end of training: kept, sharpened, or abandoned. Equal-cost
accuracy against E2.

**E4b, restart or continue (stretch).** Starts only if E4a launches by Dec 4. Two markers,
one per mode, warm-started from E3's per-question best mode, with continue handoffs
calling the live 7B. 1 variant, 3 seeds. Measured: how often each mode is chosen, by
prefix quality and level, against E3's oracle. No primary test.

---

## E5. Better or lazier?

**Arms.**

| arm | what trains |
|---|---|
| base | nothing |
| solver-only | GRPO from W_0, λ = 0.3, reward 1[correct] − λ · T_small / C̄, no handoff available. 3 seeds |
| joint | E2's V2 and V3 at λ = 0.3, already trained |
| decision-only | E1: the solver is the unchanged base model |

**Evaluation.** Every checkpoint with the handoff marker blocked by vLLM's `bad_words`, greedy.
Solo accuracy on dev at every checkpoint, and on test once at each arm's selected
checkpoint.

**Primary tests, Holm across the five levels.**

- **H5.L1 to H5.L5** For each MATH level, joint (the better of V2 and V3, chosen on dev)
  minus solver-only solo test accuracy. Across-seed t-interval.

The two hypotheses are named in advance. **Curriculum:** joint is higher on levels 3 and 4.
**Learned helplessness:** joint is lower on level 5.

---

## E6. Control by budget

**E6a, Lagrangian GRPO.** Warm start W_R. Start-only restart. The variant is V3 if it is
implemented by launch; otherwise V2. That rule is fixed now. λ starts at 0.3 and is updated
after every step:

  λ ← max(0, λ + 0.5 · (batch mean cost − B) / C̄)

Targets B of 1,000 and 1,800, 3 seeds each.

**Primary test.**

- **H6** At the final checkpoint, realized test mean cost is within 15% of B, for both
  targets, in at least 5 of the 6 runs.

**Secondary.** The path of λ. Where E6a's points fall against E2's fixed-λ frontier.

**E6b, one model for every budget (stretch).** Starts only if E6a launches by Dec 4. Budget
stated in the prompt, sampled per rollout from {1,000, 1,400, 1,800}, one dual variable per
level, 3 seeds. Measured: realized cost per stated budget. No primary test.

---

## Predictions

| quantity | prediction | surprised outside |
|---|---|---|
| V1 handoff-rate swing, λ 0.1 to 1.0, dev | 20 points | 0 to 45 |
| V2 swing | 40 points | 15 to 65 |
| V3 swing | 55 points | 30 to 75 |
| H2.1 V1 resolved | no | |
| H2.2 V2 resolved | yes | |
| H2.3 V3 resolved | yes | |
| V3 regret against A1 at λ = 0.3, test reward × 100 | 0.5 | −1 to +2 |
| E3: restart minus continue, 1.5B wrong, accuracy | +12 points | +4 to +25 |
| E3: continue's 7B tokens against restart, 1.5B right | 45% fewer | 20% to 70% |
| E3: draft minus continue, 1.5B wrong | +8 points | 0 to +20 |
| E4a: share of handoffs mid-solution at the end | 65% | 30% to 95% |
| H4: E4a minus start-only, test reward × 100 | +0.8, across-seed interval includes 0 | −1 to +3 |
| E5: joint minus solver-only, level 5 | −1.5 points | −6 to +3 |
| E5: joint minus solver-only, levels 3 and 4 | +0.5 points | −3 to +4 |
| E5: any level resolved after Holm | no | |
| E6a: λ at the end, B = 1,000 | 0.45 | 0.2 to 0.9 |
| E6a: λ at the end, B = 1,800 | 0.25 | 0.1 to 0.5 |
| H6 holds | yes | |

## What would change our minds

- **No variant's rate swings with λ:** GRPO cannot learn this decision even on a correct
  gradient. E6a then tests whether dual ascent can force it, and E4 is reported with that
  caveat.
- **V1 tracks as well as V3:** the gradient-share story was an artefact of the
  importance-sampling bug, and plain GRPO is enough.
- **E3: continue is as accurate as restart on wrong prefixes:** the inherited-errors claim
  does not replicate, and E4b's restart-or-continue choice matters less than assumed.
- **E4a abandons mid-solution handoffs:** GRPO cannot hold the behaviour dynamic
  programming found. The value of trying first is real but not reachable this way.
- **E5: a resolved level in either direction** is a finding about what joint training does
  to the solver, whichever way it goes.

---

## Amendment 1, before the learning-rate pilot (2026-12-02)

Committed after the engineering smoke test and **before any pilot run**.

**What prompted it.** The smoke test ran 3 steps at lr 1e-4, λ = 0.3, seed 0. In all three
handoff-capable configurations (V1, V3, dual ascent), the rollout handoff rate went from
9.4% to 0% after one step and stayed at 0%. At λ = 0.3 this is ambiguous: E1 found never
handing off earns almost exactly what the best question-only policy does there (dev
reward 0.562 against 0.568), so the move could be correct. It could also be a step large
enough to extinguish the action. The preregistered pilot, at λ = 0.3 only, with a guard on
answer length and accuracy only, cannot tell these apart.

**The change.** The preregistered pilot runs unchanged: V1, λ = 0.3, seed 0, 25 steps, at
1e-4 and at 2e-5. Two runs are added: the same at **λ = 0.1**, where E1's best
question-only policy hands off about 70% of the time, so losing the action means moving
away from the optimum. The rule becomes:

> **1e-4 is used unless, at either λ, it trips the collapse guard, or at λ = 0.1 its
> rollout handoff rate is 0% for 10 consecutive steps.** Otherwise 2e-5.

A falling rate at λ = 0.3 is not used, because there it may be correct. If **both** rates
extinguish handoffs at λ = 0.1, 2e-5 is used and that fact is reported with E2, since it
would mean GRPO cannot hold the action at either rate.

Nothing else in this preregistration changes.
