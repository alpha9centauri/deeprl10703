# The experiments: what we ask, what trains, how it is run

Plan of record, 2026-12-01. Supersedes `RL_RESEARCH_PROGRAM.md` and
`RL_EXPERIMENT_DESIGN.md` at the repo root.

## The research question

**Learning when to ask for help is an unusual RL problem:** one rare, costly action inside
a long generation, whose payoff is decided by a different model. Standard LLM RL (GRPO)
was built for the opposite case. So:

> What does RL need in order to learn this decision well, when should a small model ask,
> and what does learning to ask do to the small model itself?

SplitReason, RelayLLM and PyroDash each propose a handoff method and report one
accuracy-cost curve. None studies the learning problem: whether RL finds the best policy,
whether the cost knob controls behaviour, whether it learns the right moment, or what
access to help does to the learner. That is the gap these experiments target.

## Overview

| id | question | deep RL? | status |
|---|---|---|---|
| **E0** | Are the inherited results true? | no | mostly done |
| **E1** | With the model frozen, is the decision learnable, controllable, and when is it best made? | shallow RL and dynamic programming | **done** |
| **E2** | Can GRPO learn the decision inside the model, and what credit assignment does it need? | **yes** | next, by Dec 8 |
| **E3** | Should the large model restart or continue, and when? | no, a measurement | by Dec 8 |
| **E4** | Can GRPO learn *when* to hand off, and which kind of handoff? | **yes** | core by Dec 8; restart-or-continue is stretch |
| **E5** | Does access to help make the small model better or lazier? | **yes** | by Dec 8 |
| **E6** | Can a budget, not a penalty weight, set the behaviour? | **yes**, constrained RL | core by Dec 8; budget-conditioned is stretch |

## The deep RL components

| component | where it appears | why this problem stresses it |
|---|---|---|
| **Credit assignment for a rare action** | E2, E4 | One decision token sits inside hundreds of answer tokens. How the loss is aggregated decides how much gradient the decision gets |
| **Advantage and baseline design** | E2 | GRPO normalizes advantages within a group. A decision-specific advantage separates "was handing off right" from "was the answer right" |
| **Exploration of a rare action** | E2, E4 | Prompting produced 1 handoff in 7,973 questions. The action has to be put in the policy's support before RL can value it |
| **Optimal stopping** | E1, E4 | Waiting reveals whether the attempt will succeed but costs tokens. Imitating a hindsight oracle can never learn to wait |
| **Constrained RL** | E1 (shallow), E6 | Maximize accuracy subject to a cost budget, with λ as a learned dual variable |
| **Non-stationary joint training** | E5 | Solving and deciding share one network. Learning to hand off may change how well the model solves |
| **Seed variance on a flat objective** | all RL experiments | E1 found the reward nearly flat near the optimum, so seeds disagree on operating point while agreeing on reward |

## The shared setup

Used by every experiment unless it says otherwise.

| | |
|---|---|
| **Agent** | Qwen2.5-1.5B-Instruct (LoRA for RL) |
| **Partner** | Qwen2.5-7B-Instruct, frozen |
| **Data** | Week 5 MATH splits. Train (2,500) is the RL prompt pool. Dev (1,500) for every selection. Test (4,500) once, at the end. GSM8K is the control where routing should not matter |
| **Reward** | R = 1[correct] − λ · (T_small + 5 · T_big) / C̄, C̄ = 3,101 from E1 |
| **Handoff by restart** | The 7B answers from scratch, so its outcome is a lookup into E1's cache and no live 7B runs during training. This is what makes the RL affordable |
| **Handoff by continue** | The 7B continues the partial. Its outcome depends on the prefix each rollout sampled, so it needs a **live** 7B. This is the expensive case |
| **Training code** | The fixed GRPO script only (`fix-rollout-logprobs`, `0a802be`). Confirm the importance-sampling ratio reads about 1.0 on the first run |
| **Evaluation** | Greedy decoding. Handoff decisions scored against the cached 7B |
| **Statistics** | The training run is the unit: at least 3 seeds, t-intervals across seeds. Paired bootstrap over questions within a run. Holm within each preregistered family |
| **Rule** | Each experiment is preregistered before its data or training exists |

---

## E0. Verify what we inherited

**Question.** Which earlier claims hold up?

| claim | how checked | status |
|---|---|---|
| Baseline accuracies | Regenerated in E1: 1.5B 55.7%, 7B 75.7% on test, matching the earlier 55.1 / 75.7 | **verified** |
| λ has no effect on the decision | E1: with the model frozen, λ controls the rate perfectly (ρ = −1.0, every seed) | **false as a property of the reward**; open for GRPO (E2) |
| The decision gets about 0.4% of the gradient | Computed from token counts on runs where a bug weighted each sequence by its own probability | **invalid as measured**; re-measure in E2 |
| Continuing inherits the small model's errors | Not yet re-measured | **E3** |
| The GRPO headline (+2.25 over random) | Varun's own seeds: 4-run mean +1.20 [−0.75, +3.15] | **does not replicate** |

Outstanding: confirm the importance-sampling bug in W&B (`sampling/importance_sampling_ratio/mean`).

---

## E1. The decision with a frozen model (done)

**Questions.** Does the price control the decision? Is it better to try first? Does a
learned policy beat a fixed rule?

**Setup.** A cached environment, exact for a frozen greedy 1.5B and a 7B that restarts.
Handoff allowed at the start or every 64 tokens. Seven policies:

| | at the start | stopping |
|---|---|---|
| supervised | A1 plug-in | S2 myopic |
| RL | A2 REINFORCE, A3 constrained (dual ascent) | S4 REINFORCE hazard |
| dynamic programming | | S3 Longstaff-Schwartz |
| rule | | S1 threshold (the gateway's controller) |

**Results** (`results/full/E1_RESULTS.md`):

- λ controls the handoff rate: ρ = −1.0 in every seed. **H1 holds.**
- Learned stopping beats the threshold rule by +2.17 reward × 100, Holm p = 0.0004.
  **H3 holds.**
- **92% of the best policy's handoffs happen mid-solution, at a median of 256 tokens.**
  The question alone carries almost no signal; the attempt does.
- Trying first pays at low and middle budgets and stops paying at high ones.
- REINFORCE is the weakest solver, behind supervised learning and dynamic programming.

**What E1 supplies to the rest:** the optimal handoff rate at each λ, the best achievable
policy with the same information, and the per-question oracle. Together these are the
oracle line every later experiment is measured against.

---

## E2. Can GRPO learn the decision? Credit assignment (RQ1)

**Questions.**
1. Does the handoff rate GRPO learns **follow the optimal rate** as λ changes?
2. How far short of the best policy does it fall?
3. Which credit assignment closes the gap?

**Deep RL components.** Loss aggregation, decision-specific advantages, exploration of a
rare action.

**Setup.**

| | |
|---|---|
| Handoff | at the start only, restart (a two-way choice, so the optimum is computable) |
| Start policy | supervised warm-up on rescue labels from E1's cache: hand off when the 1.5B is wrong and the 7B is right. Shared by every arm |
| λ | V1 at 0.1 and 1.0; V2 and V3 at 0.1, 0.3 and 1.0 (as preregistered) |
| Seeds | 3 per cell |
| Steps | 50 to 100, checkpoints at 25, 50 and 100, selected on dev by a rule fixed in advance |

**Arms.**

| arm | credit assignment |
|---|---|
| V1 | token-mean loss (TRL's default) |
| V2 | per-sequence loss |
| V3 | a separate group-normalized advantage for the decision token; answer tokens keep the usual one (needs a custom TRL loss) |
| V4, optional | V3 with an explicit weight on the decision term |

V1 and V2 at λ 0.1 and 1.0 are what Varun's fixed rerun is running. With matching flags
his runs count as those arms, and E2 adds V3, the seeds and the oracle analysis.

**Metrics.**
- **Primary: rate tracking.** Learned handoff rate against E1's optimal rate at each λ.
- Regret against E1's question-only policy (what was learnable) and against the
  per-question oracle (the ceiling). Reported separately, so "couldn't know" and "didn't
  learn" stay apart.
- Spread across seeds, of both rate and reward.
- The decision's real share of the gradient, measured from logged batches with correct
  importance weights.

**Why rate tracking is primary.** E1 found the question carries little signal, so reward
differences between arms at the start will be small. The rate still has to move with λ.

**Cost.** About 1 to 1.5 A100-hours per run. 24 runs: V1 × 2 λ, V2 and V3 × 3 λ, 3 seeds
each. Fewer are new if Varun's matching V1 and V2 arms count.

---

## E3. Restart or continue, and when (RQ3, measured offline)

**Questions.**
1. Does the 7B inherit the 1.5B's mistakes when it continues?
2. When does continuing beat restarting, by prefix length and by prefix quality?
3. Does it help to show the 7B the partial as untrusted context instead?

**Deep RL component.** None; this is a measurement. It verifies an inherited claim and
supplies E4's oracle.

**Setup.** Take the 1.5B's greedy answers from E1's cache on MATH dev. Cut each at a line
break near 128, 256 and 512 tokens. For each prefix, generate the 7B's answer under three
handoffs:

| mode | the 7B sees |
|---|---|
| restart | the question only (already cached) |
| continue | the question and the partial, as its own text to continue |
| draft | the question and the partial, labelled as a colleague's possibly wrong attempt |

**Metrics.** 7B accuracy and tokens by mode, split by whether the 1.5B's own final answer
was right (a proxy for prefix quality) and by prefix length. The per-question best mode.
An extension of E1's stopping policy with two handoff actions, solved by dynamic
programming on the cache, answers "when should it continue rather than restart" at the
shallow level.

**Cost.** About 9,000 7B generations, 1 to 1.5 L40S-hours on Modal.

---

## E4. Can GRPO learn when to hand off? (RQ3, deep)

**Questions.** Does GRPO learn to wait when the first tokens say little? Does it capture
the value of trying first that E1 found? Does it learn when to continue rather than
restart?

**Deep RL components.** Optimal stopping, credit assignment over time, a choice between two
handoff actions.

**E4a, core: restart only.** The fixed script already allows the marker anywhere in the
answer, charges the tokens written before it, and scores the cached 7B. So E4a needs **no
new training code, only a different warm start.**

| | |
|---|---|
| Warm start | E1's stopping policy S3 at λ = 0.3, distilled into supervised targets: where S3 hands off at token t, the target is the 1.5B's own answer up to the nearest line break before t, then the marker. Mid-solution handoffs are in the policy's support from step 0, with no forced exploration |
| λ | 0.3, where E1 found trying first pays most |
| Arms | the two best credit variants from E2, or V2 and V3 if E2 has not finished; 3 seeds each |
| Runs | 6 |

**E4b, stretch: restart or continue.** Two markers, one per handoff mode. The warm-start
labels come from E3's per-question best mode. A continue handoff calls the live 7B, on the
Modal worker the gateway already serves. 1 variant × 3 seeds = 3 runs. Starts only if E4a
is launched by Dec 4.

**Baselines.** E2's start-only policy at the same λ, E1's stopping policy and threshold rule,
and fixed-checkpoint policies.

**Metrics.**
- Distribution of handoff times against S3's.
- Reward and accuracy at equal cost against E2's start-only policy. This is **the deep RL
  version of E1's H2**.
- Whether GRPO keeps, sharpens or abandons the behaviour it was warm-started with.
- For E4b, how often each mode is chosen, by prefix quality and difficulty, against E3's
  oracle.

---

## E5. Better or lazier? (RQ4)

**Question.** Does learning to ask for help improve or degrade the small model's own
solving?

**Hypotheses, both preregistered.**
- **Curriculum:** handing off hopeless questions focuses learning on the middle ones, so
  solo accuracy rises there.
- **Learned helplessness:** the model stops trying on hard questions and gets worse at
  them alone.

**Deep RL component.** Interference between two skills in one network under joint training.

**Arms.**

| arm | what trains | source |
|---|---|---|
| base | nothing | |
| solver-only GRPO | solving, no handoff action. Reward 1[correct] − λ · T_small / C̄ | **new: 3 seeds** |
| joint GRPO | solving and deciding | E2's checkpoints, free |
| decision-only | the decision, solver frozen | **E1**, unchanged by construction |

**Evaluation.** Every checkpoint with the handoff marker blocked by a logit bias, greedy, on
dev during training and on test once. Solo accuracy by MATH level.

**Metric.** Joint minus solver-only solo accuracy per level, paired bootstrap, with
intervals across seeds.

**Cost.** 3 extra training runs plus evaluation passes, about 6 GPU-hours.

---

## E6. Control by budget (RQ2)

**Question.** Can a target budget, instead of a penalty weight, reliably set handoff
behaviour?

**Deep RL components.** Constrained MDP, Lagrangian dual ascent on λ, and a
budget-conditioned policy.

**E6a, core: Lagrangian GRPO.** λ lives in one config entry read on every rollout, so the
change is about ten lines: after each step, λ ← max(0, λ + η · (batch mean cost − B) / C̄).

| | |
|---|---|
| Setup | start-only restart, E2's infrastructure and warm start |
| Targets | mean cost B of 1,000 and 1,800, bracketing E1's useful range |
| Arms | the best credit variant from E2, or V3; 3 seeds per target |
| Runs | 6 |

**E6b, stretch: one model for every budget.** The budget is stated in the prompt and sampled
per rollout from three levels, each with its own dual variable. 3 runs. Starts only if E6a
is launched by Dec 4.

**Metrics.** Realized cost and handoff rate against the target on dev and test, across
seeds. The frontier against E2's policies trained at fixed λ. The path λ takes during
training.

**Already known.** E1's constrained policy lands within about ±12% of its budget on
average. If E2 finds the decision unresponsive to λ, dual ascent will push λ up with no
effect, which is itself a diagnostic.

---

## Order and timeline

Getting E4 and E6 in by Dec 8 depends on two things. Everything deep runs on **one shared
GRPO setup**, built once. And E4 and E6 each have a **core** that is a small change to that
setup, and a **stretch** part that starts only if the core is running by a fixed date.

**Built once, used by E2 and E4 to E6:**

| piece | used by | new code? |
|---|---|---|
| The fixed GRPO script running on Modal, many runs in parallel | all | port only |
| Warm-up on rescue labels, from E1's cache | E2, E5, E6 | reuses Varun's trainer |
| Warm-up distilled from E1's stopping policy | E4 | reuses the trainer |
| V3, a decision-specific advantage | E2, then E4 and E6 | a custom loss |
| Evaluation with the handoff marker blocked | E5 | small |
| Lagrangian λ update | E6a | about ten lines |
| Continue handoffs calling the live 7B | E4b | yes, stretch |
| Budget in the prompt, one dual per level | E6b | yes, stretch |

**Day by day:**

| date | work |
|---|---|
| done | E0, mostly; E1 |
| **Dec 2** | E3 generation on Modal (about 1.5 GPU-h). **One preregistration covering E2, E4, E5 and E6, committed before any training.** Port GRPO to Modal and smoke-test it, checking the importance-sampling ratio is about 1. Build both warm-ups. Implement V3 |
| **Dec 3** | Wave 1, in parallel: E2 (24 runs), E5's solver-only arm, E4a, E6a. E4a and E6a use V2 and V3 rather than waiting for E2's verdict |
| **Dec 4** | Wave 1 finishes; dev selection. Wave 2: E4b and E6b, if their cut lines are met. E5 evaluation on every checkpoint so far |
| **Dec 5** | Wave 2 finishes. Remaining E5 evaluations. Anything that failed is rerun once, and only once |
| **Dec 6** | Test evaluation of every selected policy, once |
| **Dec 7** | Analysis and write-up |

**Compute.** Each run is about 1 to 1.5 A100-hours.

| | runs |
|---|---|
| E2 | 24, fewer if Varun's matching arms count |
| E5 solver-only | 3 |
| E4a | 6 |
| E6a | 6 |
| E4b, stretch | 3 |
| E6b, stretch | 3 |
| **total** | **about 39 core runs plus 6 stretch, 50 to 65 A100-hours**, plus about 10 GPU-hours of evaluation |

In wall-clock time that is two waves of about 15 to 20 parallel containers on Modal. Check
the dashboard's current A100 rate before launching wave 1; Colab and the lab GPUs can take
overflow.

**Cut lines, decided now so they are not decided under pressure:**

| if | then |
|---|---|
| GRPO is not running cleanly on Modal by the end of Dec 2 | E2 and E5 move to Colab or the lab GPUs. E4 and E6 shrink to their core at one λ and one target, 3 seeds each |
| E4a or E6a is not launched by Dec 4 | Its stretch part does not start |
| No credit variant tracks λ in E2 | E6a still runs: dual ascent pushing λ up with no effect is itself the diagnostic. E4b is dropped |
| Anything is still running on Dec 6 | It is reported as incomplete. Test evaluation does not wait |

**Never cut:** 3 seeds per arm, and test touched once. A result with one seed or a
re-touched test set would not survive the scrutiny this project has applied to everyone
else's numbers.

**For the Dec 8 report:** E1 to E6 at their core: whether GRPO can learn the decision and
what credit assignment it needs (E2), whether it learns when to ask (E4a) and how the 7B
should take over (E3), whether a budget can set the behaviour (E6a), and what learning to
ask does to the small model (E5). E4b and E6b are in if their cut lines are met, and are
the first follow-ups if not.

## Before claiming novelty

The gap claims rest partly on papers not yet read in full: RouteWeaver (E2's decision
advantage), TACIT-Switch and PyroDash (E3, E4), and CoRL and a constrained-GRPO safety
paper (E6). Read them before writing the related-work section. SplitReason and RelayLLM
are confirmed to exist and to be close.
