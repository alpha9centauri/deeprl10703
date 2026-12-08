# Video narration: 3 minutes, 9 slides

Timed at 150 words a minute: 444 words, about 178 seconds, leaving a few seconds of slack.
Speakers: Cady opens and runs RQ3; Connor presents RQ1; Varun presents RQ2.

| # | Slide | Speaker | Seconds |
|---|---|---|---|
| 1 | Title | Cady | 8 |
| 2 | Motivation | Cady | 20 |
| 3 | Approach | Cady | 24 |
| 4 | RQ1 | Connor | 26 |
| 5 | RQ2 | Varun | 25 |
| 6 | RQ3-A | Cady | 20 |
| 7 | RQ3-B | Cady | 20 |
| 8 | RQ3-C | Cady | 20 |
| 9 | Conclusion | Cady | 16 |

---

**1. Title (Cady)**

Hi, we're Connor, Cady and Varun. We ask: who should answer, a small language model or a
large one?

**2. Motivation (Cady)**

Small models are cheap but make more mistakes. Large models are more accurate but cost far
more. If we knew in hindsight which model gets each MATH question right, we would beat the
large model's accuracy at 39% of its cost. So: can a model learn when to ask for help?

**3. Approach (Cady)**

We use MATH competition problems and Qwen 2.5 models, and price a large-model token at five
small ones. The reward is correctness minus λ times compute, and every method is compared with
random routing at the same rate or cost. Routing and offloading papers report cost curves. We ask whether
the decision itself can be learned, in three steps.

**4. RQ1, learning to route (Connor)**

First, routing. Our router saved 30% of the large model's compute, but at equal cost it tied
random routing, and RL did not help. Reading the small model's hidden state did: plus 2.35
points, and ahead of random on all four held-out sets. Yet RL added only 0.14 over the same
router trained without RL. The gain comes from the signal, not from RL.

**5. RQ2, learning to hand off (Varun)**

Second, we trained the small model with GRPO to write a handoff token. Our first run beat random handoff by 2.25 points, but only one of three reseeds reproduced
it. We then found a bug: sampling log-probabilities were recorded as zero, so short handoffs
dominated the gradient. With the fix, the model stops handing off and scores below the small
model alone.

**6. RQ3-A, better training (Cady)**

So is the problem the training method? We cached every answer, which makes the task an exact
MDP. Across 24 GRPO runs with three credit-assignment schemes, and with a learned budget, every
run learned to stop asking. The best policy we found recovers 1.1 of the 16.8 points available.

**7. RQ3-B, why it is hard (Cady)**

Why? The small model knows when a question is hard: it predicts its own failure with AUROC
0.84. But it cannot tell whether the large model would fix it, only 0.65, because both models
find the same questions hard. On the hardest questions, the large model usually fails too.

**8. RQ3-C, what helps (Cady)**

So we changed the partner instead of the training. The 7B writing Python fails on different
questions: it wins on counting problems, where it can enumerate, and loses on algebra. With it,
the same simple policy captures a quarter of the possible gain, three times the edge of the
standard 7B.

**9. Conclusion (Cady)**

Our conclusion: allocation depends on how complementary the models are, not only on training.
Small models need partners that solve different problems, not bigger copies of themselves. Next,
we would train RL to choose among several such partners. Thank you.

---

## If a take runs long

Cut in this order, each saves about 4 seconds:

1. Slide 3: drop "Routing and offloading papers report cost curves."
2. Slide 6: drop "and with a learned budget."
3. Slide 9: drop the "Next" sentence; the slide shows it.

## Sources for every number said aloud

| Said | Source |
|---|---|
| 39% of its cost, beats the large model | `experiments/rl_cooperation/results/full/e1_summary.csv`, test, λ = 0.3: oracle 78.4% at 1,222 vs. 7B 75.7% at 3,144 |
| 30%, +0.06 | `poster/inputs/carpenter_comparison_results.json` (`gateway.confirmed`, `gateway.blind`) |
| RL did not help on question text; state router +2.35, four of four held-out sets; RL adds 0.14 | `slides/inputs/carpenter_gateway_rl_comparisons.csv` (−0.18); `slides/inputs/carpenter_worker_state_contrasts.csv` (Carpenter, `main` at `0fb5686`): MATH gateway − random +2.35 [1.66, 3.04], all four populations above 0, gateway − supervised gateway +0.14 [−0.20, +0.48] |
| +2.25, 1 of 3 reseeds | `poster/inputs/chandra_final6_seeds.csv` |
| Bug, and post-fix collapse below the small model | Chandra, `handoff-rl-results` at `697ebf5`: `HANDOVER.md` section 5 and `tables/final7_dev.csv` (60.1, 60.3 vs. 63.4) |
| 24 GRPO runs, all stop asking; budget runs | `experiments/rl_cooperation/results/full/DEEP_LOG.md`, `wave1_tests.json` |
| 1.1 of 16.8 | `e1_exploratory.json` (S3 minus never asking), `e1_summary.csv` (oracle) |
| AUROC 0.84 and 0.65 | `PROBE_RESULTS.md` |
| Code wins counting, loses algebra; a quarter; three times | `PARTNERS_RESULTS.md`: subject table, 25% share, +4.8 vs. +1.6 at equal cost |

## Rubric check

| Criterion | Where the video covers it |
|---|---|
| Problem, motivation, contributions | Slide 2 states the problem and what perfect allocation would buy; slide 3 frames the three questions; slide 9 restates one finding per question |
| Motivation → method → results → impact | Slides 2, 3, 4 to 8, 9, in that order; each headline is the slide's one claim |
| Delivery and timing | About 178 s at 150 words a minute; three speakers; the cut list above recovers 12 s |
| Visual quality | One claim, one chart or stat per slide; body text 19 pt or larger; only source notes and slide 9's last line are smaller |
| Background and related work | Slide 3: routing, offloading, learning to defer |
| Technical depth | Reward (slide 3), exact MDP and GRPO variants (6), the importance-sampling bug (5), probes (7) |
| Points the poster missed | Carpenter's final worker-state router (4), the equal-cost and rigor details (3, 9), the partner examples (8) |
