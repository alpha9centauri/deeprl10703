# E1 preregistration: can a policy learn when to ask for help, with the model frozen?

Committed **before any E1 data was generated.** Written 2026-12-01. Nothing below is revised
after seeing results; actuals go beside the predictions in `e1_predictions.json`.

Answers RQ1 (controllability) and RQ2 (timing) of `RL_RESEARCH_PROGRAM.md` at the repo
root.

## Data

Week 5 MATH splits, unchanged:

| split | n | sha256 (first 12) | used for |
|---|---|---|---|
| train | 2,500 | `3083aede704c` | fitting every policy |
| dev | 1,500 | `1e513893c523` | every selection: hyperparameters, thresholds, which policy is "best" |
| test | 4,500 | `f3712ddc29ac` | once, at the end |

Generated fresh in one pass on Modal for this experiment; no earlier generation is reused.

- **1.5B and 7B**, greedy, 2,048 max new tokens, 4,096 context, vLLM 0.21.0 with
  `generation_config="vllm"`, the project's prompt and math-verify 0.9.0 scorer.
- **The 1.5B's per-token logprobs.**
- **The 1.5B's final-layer hidden state at the last prompt token**, from transformers
  5.8.1 in bf16. These are the question features.

**One deviation from `RL_RESEARCH_PROGRAM.md`:** one greedy trajectory per question, not 8
sampled ones. Every deployment in the project is greedy. A stopping policy fitted on
sampled trajectories and deployed on greedy ones would have miscalibrated thresholds,
because greedy logprobs run higher.

## The environment

Restart mode. A handoff's outcome does not depend on the partial, so the cache **is** the
environment and no model runs during training.

- **Decision points:** t ∈ {0, 64, 128, …, 1,984}. A handoff at t is available only while
  the 1.5B's answer is still running at t.
- **Reward:** R = 1[correct] − λ · (T_small + 5 · T_big) / C̄, where C̄ = 5 × the 7B's
  mean output tokens on train.
  - Hand off at t: correct = the 7B's answer; T_small = t; T_big = the 7B's tokens.
  - Never hand off: correct = the 1.5B's answer; T_small = its length; T_big = 0.
- **λ grid:** {0.05, 0.1, 0.2, 0.3, 0.5, 1.0}. **Primary λ = 0.3.**

## Features

- **Question:** the hidden state, reduced by PCA to 32 dimensions fitted on train.
- **Attempt so far, at t ≥ 64:** mean, min and standard deviation of the logprobs so far,
  the share below log 0.5, the mean over the last 64 tokens, and log t. Logprobs are clipped
  at −20.
- **Question prior inside the stopping policies:** predicted P(1.5B correct) and
  P(7B correct) from the question features. Out-of-fold on train, from the full-train fit on
  dev and test.

## Policies

Every policy is fitted on train, tuned on dev, and evaluated once on test. Policies that
train stochastically get 5 seeds.

**At-start (E1a):** one decision at t = 0, from question features only.

| id | policy | kind |
|---|---|---|
| A1 | Plug-in: logistic P(1.5B correct) and P(7B correct); act on higher expected reward | supervised |
| A2 | Linear-softmax policy trained by REINFORCE on the reward at fixed λ, bandit feedback only | RL |
| A3 | A2 with λ learned by dual ascent to a cost budget of 1,000, 1,400 or 1,800 | constrained RL |

**Stopping (E1b):** may hand off at any decision point.

| id | policy | kind |
|---|---|---|
| S1 | A1's start decision, then hand off at the first checkpoint whose last-64 mean logprob is below a threshold fitted on train. The gateway's confidence controller, reused | rule |
| S2 | A1's start decision, then hand off once predicted P(1.5B correct) makes handing off now worth more than finishing | myopic supervised |
| S3 | Regression-based optimal stopping (Longstaff–Schwartz): backward induction over checkpoints with fitted continuation values | offline RL / dynamic programming |
| S4 | Logistic stopping hazard over all decision points, trained by REINFORCE | RL |

**References:** 1.5B alone, 7B alone, same-rate random handoffs at t = 0, and the
per-question hindsight oracle as a ceiling.

**"Best"** means highest mean dev reward at λ = 0.3, ties going to the simpler policy.

## Primary tests

Holm-corrected across H1 to H3. Test-set comparisons are paired bootstrap over questions
(B = 10,000). RL policies are also reported across their 5 seeds.

- **H1, controllability.** A2's handoff rate falls monotonically as λ rises: Spearman ρ < 0
  across the grid, for every seed.
- **H2, the value of trying first.** At λ = 0.3, the best stopping policy (of S2, S3, S4)
  earns more test reward than the best at-start policy (of A1, A2).
- **H3, learning against a rule.** At λ = 0.3, the better of S3 and S4 against S1.

Secondary: A2 against A1, RL against supervised at the start, where A1 has full
information and is expected to win. Also A3's budget error, and the share and timing of
mid-solution handoffs.

## Predictions

| quantity | prediction | surprised outside |
|---|---|---|
| 1.5B alone, test accuracy | 55 | 52 to 58 |
| 7B alone, test accuracy | 76 | 73 to 79 |
| C̄ | 3,000 | 2,700 to 3,300 |
| H1 | holds, ρ = −1 for every seed | any seed with ρ > −0.8 |
| A1 handoff rate at λ = 0.3, test | 20% | 10% to 35% |
| A1 excess over same-rate random at λ = 0.3, test | +1.5 points | 0 to +3 |
| A2 minus A1, test reward × 100 | −0.3 | −1.5 to +0.5 |
| A3 achieved cost, test | within 10% of budget | beyond 20% |
| H2: best stopping minus best at-start, test reward × 100 | **+1.5, interval excludes 0** | below 0 or above +4 |
| Share of the best stopping policy's handoffs after t = 0 | 25% | 10% to 50% |
| Their median t | 256 | 128 to 640 |
| H3: learned minus threshold, test reward × 100 | +0.5, interval includes 0 | below −1 or above +2 |

## What would change our minds

- **H1 fails** with the language model's training removed entirely: the reward itself does
  not control the decision, and the problem is the reward design, not the optimiser.
- **H2 at or below zero:** trying first is not worth its cost for this pair of models. The
  at-start design was right, and E3 (hand-over) loses its motivation, since it depends on
  mid-solution handoffs.
- **S1 matches or beats S3 and S4:** a fixed threshold suffices. That is useful for the
  gateway and humbling for the RL claim.
