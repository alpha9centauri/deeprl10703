# handoff-rl, Week 2 part 2 pre-registration

Written and committed **before any GPU run in this part**. Current time at writing:
**2026-11-04 18:40 PST**. Earlier pre-registrations: `PREREG.md` (Week 1),
`PREREG_week2.md` (Week 2 part 1, with its amendment). Cost accounting and the
"big alone means the Week 1 system" convention carry over from
`PREREG_week2.md` unchanged.

Cost rule: `cost = small_tokens x 1 + big_tokens x c_b`, c_b = 5 main. **Every**
small token generated counts, including extra samples and tokens spent before a
question is sent on.

Seeds, recorded up front: half split **20261104** (same as Week 2), sampling seed
**20261104**, GRPO train-subset seed **20261104**, GRPO eval-subset seed
**20261105**.

---

## Part A - curve readout at fixed budgets (CPU only)

**What is measured.** For each method and each budget, the best accuracy among that
method's points whose mean cost is at or under the budget, with no interpolation,
and "none" where no point fits. Budgets are 40 / 60 / 80 / 100% of big alone's mean
cost at c_b = 5:

| Dataset | big alone cost | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| GSM8K | 1460.8 | 584.3 | 876.5 | 1168.6 | 1460.8 |
| MATH-500 | 3119.6 | 1247.8 | 1871.8 | 2495.7 | 3119.6 |

No success criterion is attached to Part A; it is a reporting format.

**A3.** The A2 readout picks the best threshold or lambda with hindsight on the
whole dataset. For Router 2 I will additionally report a *cross-fitted budget*
readout: on each half, pick the lambda with the highest accuracy among those whose
mean cost on that half is at or under the budget, apply it to the other half, and
pool. The difference between the two rows is the hindsight effect.

### Fixed points: determined, not predicted

These follow by arithmetic from numbers already reported in Week 1, so they are not
predictions and should not count as calibration. GSM8K: small alone 74.91 fits every
budget; handoff 75% (748.8) fits 60% and up; handoff 50% (1042.9) fits 80% and up;
handoff 25% (1309.3) and big alone (1460.8) fit only 100%. MATH-500: small alone
54.80 fits every budget; handoff 75% (1760.9) fits 60% and up; handoff 50% (2190.5)
fits 80% and up; handoff 25% (2686.1) and big alone (3119.6) fit only 100%.

### Router curves: predicted

The GSM8K Router 1a (boxed log-prob) curve was printed in the Week 2 session, so
that row is a read-off rather than a prediction and is marked. The rest are blind.

| Dataset | Method | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| GSM8K | Router 1a boxed *(read-off)* | 81.0 | 86.1 | 88.8 | 90.7 |
| GSM8K | Router 1b boxed | 80.0 | 84.5 | 87.5 | 89.4 |
| GSM8K | Router 1a mean | 80.0 | 85.0 | 88.0 | 90.4 |
| GSM8K | Router 1b mean | 79.5 | 84.0 | 87.2 | 89.2 |
| GSM8K | Router 2 | 82.5 | 86.5 | 89.3 | 91.2 |
| GSM8K | Router 2 cross-fitted | 81.5 | 85.5 | 88.5 | 90.8 |
| MATH-500 | Router 1a boxed | 60.5 | 65.0 | 71.5 | 75.2 |
| MATH-500 | Router 1b boxed | 60.0 | 65.0 | 70.5 | 74.2 |
| MATH-500 | Router 1a mean | 60.0 | 64.5 | 71.0 | 76.0 |
| MATH-500 | Router 1b mean | 59.5 | 64.5 | 70.0 | 74.0 |
| MATH-500 | Router 2 | 63.0 | 69.0 | 73.5 | 75.8 |
| MATH-500 | Router 2 cross-fitted | 62.0 | 68.0 | 72.5 | 75.3 |

I expect the cross-fitted rows to sit 0.5-1.5 points below the hindsight rows.

---

## Part B - Router 3, agreement across small-model samples

**What is measured.** For k = 2, 3, 4: the agreement score (fraction of the first k
sampled answers equivalent to the Week 1 greedy answer under math-verify, a missing
box counting as disagreement); the accuracy-vs-cost curve of Router 3a (keep greedy
if agreement >= threshold, else big alone) and Router 3b (else handoff 25%); their
cross-fitted operating points; Router 2+ (Router 2 plus the k = 2 agreement feature,
cost including the two extra samples); and the AUC of agreement for predicting
"the greedy small answer is right". No success criterion.

**The cost that dominates this part.** The extra samples are charged in full. If a
sample averages about as many tokens as the greedy answer, the floor cost of
Router 3 - keeping every question - is roughly `small x (1 + k)`:

| Dataset | k = 2 floor | k = 3 floor | k = 4 floor |
|---|---|---|---|
| GSM8K | ~970 | ~1300 | ~1630 |
| MATH-500 | ~1910 | ~2560 | ~3210 |

**Predicted budget behaviour.** Against the budgets above I predict Router 3a/3b
and Router 2+ are **"none" at 40% and 60% on both datasets**, that k = 4 is "none"
at every budget on GSM8K (floor ~1630 > 1460.8) and appears only at 100% on
MATH-500, and that k = 3 on GSM8K appears only at 100%. Where they do appear I
predict GSM8K k = 2 Router 3a around 85 at the 80% budget and 89.5 at 100%, and
MATH-500 k = 2 Router 3a around 73 at 80% and 75 at 100%.

**Predicted operating points (c_b = 5).** Router 3a k = 2: GSM8K 90.5 at cost 2100;
MATH-500 75.0 at cost 4300. Router 3a k = 4: GSM8K 91.0 at cost 2800; MATH-500 75.5
at cost 5600. Router 3b runs ~1.5-2.5 points below 3a, as in Week 2. Router 2+:
GSM8K 91.2 at cost 2050; MATH-500 75.8 at cost 4400.

**Predicted AUC of agreement for "greedy is right".**

| Dataset | k = 2 | k = 3 | k = 4 | (Week 2 Router 2 AUC) |
|---|---|---|---|---|
| GSM8K | 0.75 | 0.79 | 0.81 | 0.8001 |
| MATH-500 | 0.74 | 0.78 | 0.80 | 0.8673 |

Agreement at k = 2 takes only three values (0, 0.5, 1), which caps how well it can
rank; I expect it to catch up as k grows but not to beat the MATH-500 log-prob
classifier at k = 4.

---

## Part C - GRPO smoke test

**What is measured.** Whether GRPO training of the 1.5B runs on GPU 1 at all, the
settings that fit, seconds per step, peak GPU memory, reward and KL at steps 1, 10,
25 and 50, and eval accuracy on the 200 held-out questions before and after. This
is a feasibility test, not a results run.

**C3 gate.** The training environment's greedy accuracy on the 200 eval ids must be
within **4 points** of the Week 1 small-model accuracy on the same ids, otherwise
stop. Predicted: Week 1 ~75 on those ids, training env ~74, difference about
**-1**, comfortably inside the gate. I expect a small loss from `max_new_tokens`
1024 against Week 1's 2048 rather than from any real disagreement.

**C4 predictions.** I predict **4 prompts x 8 generations fits**, with peak memory
around **21 GB** of the 24 GB card, and that the binding constraint is the logits
tensor during the log-prob passes rather than the weights or the KV cache: 32
sequences x 512 completion tokens x 151,936 vocabulary at bf16 is about 5 GB if
materialised at once. If it does not fit I expect 2 prompts x 8 generations to.
Predicted **90 seconds per step** with Hugging Face generation, so about **75
minutes** for 50 steps.

Reward mean (fraction of sampled completions correct, temperature 0.9, 512 token
cap): step 1 **0.45**, step 10 **0.50**, step 25 **0.55**, step 50 **0.58**. KL:
step 1 **0.000**, step 10 **0.010**, step 25 **0.025**, step 50 **0.040**.
Eval accuracy before **74**, after **76**: 50 steps is far too few to move much, and
most of what moves will be format rather than reasoning.

**C6.** I predict the vLLM colocate speed check is **skipped**: it needs a vLLM
build in the training env that works on driver 530, and the CUDA 12 constraint that
forced vllm 0.19.1 in the generation env applies again. I will cap the attempt at
one hour as instructed.

**C7 predictions.** AWQ 4-bit 7B on the 200 ids: **90.5**, against a predicted
**92.0** for the Week 1 bf16 7B on the same ids, so a loss of about **1.5 points**.
Peak GPU memory at `gpu_memory_utilization=0.40`: about **9.8 GB**. On whether
4-bit 7B and training fit together: I predict **no** at these settings - roughly
9.8 GB for the vLLM process plus roughly 21 GB for training is about 31 GB against
24 GB - and that making it fit needs either a much smaller training footprint
(fewer generations, shorter completions) or a lower vLLM utilisation, which I will
quantify with the measured numbers rather than guess.

**500-step estimate.** At a predicted 90 s/step, a 500-step run is about **12.5
hours**. I will recompute this from the measured rate.

---

## What would make me doubt the result

- A Part A readout where a router beats the ceiling at any budget, which would mean
  the curve and the ceiling were computed under different cost accounting.
- An agreement AUC near 0.5, which would mean the sampled answers carry no
  information about the greedy answer's correctness.
- A GRPO reward that is already near 1.0 at step 1, which would mean the reward is
  being computed against something easier than the real answer.
- A GRPO reward that moves a lot in 50 steps, which at this scale would more likely
  indicate a reward bug than real learning.
