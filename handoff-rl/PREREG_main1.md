# Main method part 1 — pre-registration

Committed **before any GPU run**. Time at writing: **2026-11-18 08:13 PST**.
Prior pre-registrations: `PREREG.md`, `PREREG_week2.md`, `PREREG_week2b.md`,
`PREREG_selfroute.md`.

## Why this exists

Prompted self-routing failed: across 7,973 questions the 1.5B wrote HANDOFF once
and ignored the output format 88% of the time. A policy cannot learn the value of
an action it never takes, so the action has to be put in its mouth first
(supervised warm-up) and then forced during exploration (epsilon-forced handoffs
in GRPO).

## Data discipline

Train on the Week 5 **TRAIN** split, develop and evaluate on **DEV**. No test set
is touched anywhere in this work. Warm-up data is a seeded 2,000 + 2,000 subset of
TRAIN; the GRPO pilot draws its prompts from TRAIN **excluding** that subset, so
the policy is not re-fit on its own warm-up targets.

Seeds, fixed now: warm-up subset **40201**, warm-up holdout **40202**, DEV eval
subsets **40203**, GRPO prompt order **40204**.

## Marker and sampling

The handoff marker is the literal string `<HANDOFF>` — ordinary text, no new
token, no embedding resize. Every small-model generation uses it as a stop
string. Sampling is pinned everywhere: `generation_config="vllm"` offline and
`--generation-config vllm` on the server, with sampling parameters set explicitly
on each request. Every run prints the effective settings for its first request.

## Cost and reward

`cost = small_tokens x 1 + big_tokens x 5`, counting the small model's tokens
**before** the handoff and the 7B's continuation tokens after it.
`C_big` = mean big-alone cost on the 4,000-question warm-up subset, measured in E1.
GRPO reward: `R = 1[correct] - lambda * cost / C_big`, lambda = 0.3.

---

## E0 — server and reference check

**Measures:** that the 7B behind a vLLM server is the same model we measured
offline, and that it will continue an assistant turn rather than starting a new one.

**Success:** server and offline greedy accuracy agree within **2 points** per
dataset on 200 seeded DEV questions. Stop if not.

**Predicted:** agreement within **0.5 points** on both. The two paths differ in
sampling defaults — the served path merges the model's `generation_config.json`
while the offline path ignores it — which is exactly the bug Cady found in Week 5,
so both sides are pinned here. I expect the residual gap to be batched-decoding
nondeterminism, which Week 2 measured at 1.9% per-question disagreement on GSM8K
and 7.6% on MATH, i.e. a few tenths of a point in aggregate.

## E1 — warm-up data

**Measures:** for each of 4,000 TRAIN questions, which option is the cheapest
correct one, and the label distribution that follows. Three target classes:
1. **no handoff** — small alone was right; target is its full answer.
2. **handoff mid-solution** — cheapest correct cut; target is the prefix + `<HANDOFF>`.
3. **handoff immediately** — only big alone was right; target is `<HANDOFF>` alone.
Questions nothing solves are dropped.

**Predicted label shares** (after dropping the unsolvable), from the Week 1
ceiling breakdown adjusted for the Week 5 GSM8K train pool being easier:

| Dataset | no handoff | mid-solution | immediate | dropped |
|---|---|---|---|---|
| GSM8K | 87% | 10% | **3%** | 3% |
| MATH | 65% | 28% | 7% | 16% |

**I expect to trip the under-5% rule on GSM8K "handoff immediately"** and will
report before training. The cause is structural: on easy questions where the small
model fails, a cut usually rescues it more cheaply than big-alone does, so the
immediate-handoff class is squeezed from both sides.

**Predicted C_big ≈ 2,300** (GSM8K ≈ 1,450, MATH ≈ 3,150, averaged over the
50/50 subset).

## E2 — supervised warm-up

**Measures:** whether two epochs of LoRA on those targets produce a model that
emits `<HANDOFF>` at sensible times, **with no handoff instruction in the prompt** —
the behaviour must come from training, not prompting.

**Success:** handoff rate between **5% and 60%**, and
`P(handoff | small wrong) >= 2 x P(handoff | small right)`.

**Predicted:**

| Dataset | Handoff rate | Accuracy | Mean cost | % of big alone | P(h\|wrong) | P(h\|right) |
|---|---|---|---|---|---|---|
| GSM8K | 15% | 88.0 | 600 | 41% | 45% | 10% |
| MATH | 33% | 62.0 | 1,800 | 57% | 60% | 20% |

Predicted split of handoffs: about **25% at the very start**, 75% mid-solution,
following the label mix. **Predicted outcome: PASS on both datasets** — imitation
of a hindsight-optimal label is a much easier learning problem than discovering
the action, and the 4.5x and 3x discrimination ratios I predict clear the 2x bar
with room. The risk is the opposite failure: the model learns to emit the marker
on a surface cue (long question, unusual symbols) rather than on difficulty.

## E3 — GRPO pilot

**Implementation:** TRL 1.14.2 supports a custom `rollout_func` returning
`prompt_ids`, `completion_ids`, `logprobs` plus extra fields, and accepts an
`env_mask` (1 = model token, 0 = environment token) that it uses as the loss mask.
That is exactly the contract needed, so no hand-written loop: the 7B's
continuation tokens enter the sequence with `env_mask = 0` and take no gradient.

**Sanity check:** with lambda = 0 and epsilon = 0 the reward is just correctness,
so the mean reward of the warm-up adapter's first 5 steps should sit near its E2
dev accuracy. Predicted reward **0.70** against E2 dev accuracy **0.75** — lower
because rollouts sample at temperature 0.9 while E2 evaluates greedily.

**Success:** by step 200 on DEV, **lower mean cost than E2 at equal or better
accuracy**, with the paired bootstrap CI on cost excluding zero. I read "equal or
better accuracy" as the accuracy difference not being significantly negative.

**Predicted:** reward mean rising 0.62 → 0.70 over 200 steps; handoff rate rising
from the E2 level toward **22% (GSM8K) / 40% (MATH)** as lambda rewards cheap
correct answers; forced-exploration share falling 20% → 0% by step 100 as
specified. Cost down about **12%** against E2 with the CI excluding zero, accuracy
down about **0.8 points** with its CI straddling zero.

**Predicted outcome: PASS, but narrowly**, and I would not be surprised by a
failure in either direction. 200 steps at 4 prompts is 800 prompts, which is small
for a policy-gradient method, and lambda = 0.3 against a reward of at most 1 means
the cost term can move the optimum a long way if the accuracy signal is weak.

## What would make me doubt the result

- A warm-up handoff rate near 0% or near 100%: the model learned a constant, not a
  policy, and every later comparison is vacuous.
- GRPO reward rising while dev accuracy falls: the policy is exploiting the cost
  term by handing off everything, or by answering nothing.
- A forced-exploration share that does not fall to 0 by step 100, which would mean
  the schedule is not wired to the step counter.
- E3 cost falling with no change in handoff rate, which would mean the saving is
  coming from truncated answers rather than from routing.
