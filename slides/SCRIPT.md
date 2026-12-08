# Video narration: 3 minutes, 9 slides

Timed at 150 words a minute: 444 words, about 178 seconds. Use the cut list below if a take runs long.
Speakers: Cady opens and runs RQ3; Connor presents RQ1; Varun presents RQ2.

| # | Slide | Speaker | Seconds |
|---|---|---|---|
| 1 | Title | Cady | 8 |
| 2 | Motivation | Cady | 20 |
| 3 | Approach | Cady | 25 |
| 4 | RQ1 | Connor | 26 |
| 5 | RQ2 | Varun | 26 |
| 6 | RQ3-A | Cady | 16 |
| 7 | RQ3-B | Cady | 18 |
| 8 | RQ3-C | Cady | 22 |
| 9 | Conclusion | Cady | 17 |

---

**1. Title (Cady)**

Hi, we're Connor, Cady and Varun. We ask: who should answer, a small language model or a
large one?

**2. Motivation (Cady)**

Small models are cheap but make more mistakes. Large models are more accurate but cost far
more. An oracle that picks the right model for each MATH question in hindsight would beat the
large model's accuracy at 39% of its cost. So: can a model learn when to ask for help?

**3. Approach (Cady)**

We use MATH problems and Qwen 2.5 models. The reward is correctness minus λ times a token cost,
where a large-model token costs five small ones. Every method is compared with random selection
at the same handoff rate or cost. Prior work on routing and offloading reports cost curves. We
ask when delegation can be learned, and why it fails, in three steps.

**4. RQ1, learning to route (Connor)**

First, an external router. It reads the question and the small model's hidden state, and routes
before answering or after 256 tokens. Trained with RL, it beats random routing at equal cost by
2.35 accuracy points, and stays ahead on all four held-out sets. But RL adds only 0.14 over the
same router trained with supervised learning. The gain comes from the internal information.

**5. RQ2, learning to hand off (Varun)**

Second, we trained the small model itself with GRPO to emit a handoff marker. Our first run beat
same-rate random handoff by 2.25 points, but only one of three repeat runs reproduced it. We then
found a bug: missing sampling log-probabilities made GRPO downweight complete solutions, so short
handoffs dominated the updates. After the fix, handoffs disappear and accuracy falls below the
original small model.

**6. RQ3-A, better training (Cady)**

So is the problem the training method? With precomputed answers, we can score any policy exactly.
In all 24 fixed-penalty GRPO runs, the model stopped handing off. The best policy we tested
captures 1.1 of 16.8 potential reward points.

**7. RQ3-B, why it is hard (Cady)**

Why? From its hidden states, we can predict the small model's own failure with
AUROC 0.84, but whether the large model can rescue it only at 0.65. Both models struggle with the
same questions. Knowing that you need help is different from knowing who can help.

**8. RQ3-C, what helps (Cady)**

So we changed the partner instead of the training. The 7B writing Python fails on different
questions: it wins on counting problems, where it can enumerate, and loses on algebra. With the
same routing method, it captures a quarter of the potential reward gain, with three times the
accuracy edge of the standard 7B.

**9. Conclusion (Cady)**

Our conclusion: effective delegation depends on the choice of partner, not only on the learning
method. The best partner is not necessarily the largest model, but one with complementary
capabilities. Next, we would train RL to choose among several such partners. Thank you.

---

## If a take runs long

Cut in this order, each saves 2 to 4 seconds:

1. Slide 3: drop "Prior work on routing and offloading reports cost curves."
2. Slide 8: drop ", with three times the accuracy edge of the standard 7B".
3. Slide 9: drop the "Next" sentence; the slide shows it.

## Sources for every number said aloud

| Said | Source |
|---|---|
| 39% of its cost, beats the large model | `experiments/rl_cooperation/results/full/e1_summary.csv`, test, λ = 0.3: oracle 78.4% at 1,222 vs. 7B 75.7% at 3,144 |
| +2.35, four of four held-out sets, RL adds 0.14 | `slides/inputs/carpenter_worker_state_contrasts.csv` (Carpenter, `main` at `0fb5686`): MATH gateway − random +2.35 [1.66, 3.04], gateway − random above 0 on all four populations, RL gateway − supervised gateway +0.14 [−0.20, +0.48] |
| +2.25 over same-rate random, 1 of 3 repeat runs | `poster/inputs/chandra_final6_seeds.csv` |
| Bug, and post-fix collapse below the small model | Chandra, `handoff-rl-results` at `697ebf5`: `HANDOVER.md` section 5 and `tables/final7_dev.csv` (60.1, 60.3 vs. 63.4) |
| 24 fixed-penalty GRPO runs stop handing off | `experiments/rl_cooperation/results/full/DEEP_LOG.md`, `wave1_tests.json` |
| 1.1 of 16.8 reward points | `e1_exploratory.json` (S3 minus the 1.5B alone), `e1_summary.csv` (oracle) |
| AUROC 0.84 and 0.65 | `PROBE_RESULTS.md` |
| Python wins counting, loses algebra; a quarter of the reward gain; three times the accuracy edge | `PARTNERS_RESULTS.md` and `partners_pairings.csv`, λ = 0.3: subject table; share of the oracle's reward gain 0.25 (4.3 of 17.2 points); +4.8 vs. +1.6 accuracy points over equal-cost random |

## Rubric check

| Criterion | Where the video covers it |
|---|---|
| Problem, motivation, contributions | Slide 2 states the problem and what ideal model selection (the oracle) would buy; slide 3 frames the three questions; slide 9 restates one finding per question |
| Motivation → method → results → impact | Slides 2, 3, 4 to 8, 9, in that order; each headline is the slide's one claim |
| Delivery and timing | About 178 s at 150 words a minute; three speakers; the cut list above recovers about 9 s |
| Visual quality | One claim, one chart or stat per slide; body text 19 pt or larger; only source notes and slide 9's last line are smaller |
| Background and related work | Slide 3: routing, offloading, learning to defer |
| Technical depth | Reward (slide 3), controlled environment and GRPO runs (6), the importance-sampling bug (5), probes (7) |
| Points the poster missed | Carpenter's RL decision-model router (4), the equal-cost and rigor details (3, 9), the partner examples (8) |
