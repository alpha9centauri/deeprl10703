# Worker-state routing with a trained Laya decision model

A Laya gateway trained on 75% MATH and 25% GSM8K beat random routing at the same output cost on all four evaluations. On the project's 4,500 MATH questions, the gateway gained 2.35 percentage points (pp), with a paired 95% interval of [1.66, 3.04]. Adding a checkpoint helped most on GSM8K, where the two-stage policy beat the gateway by 0.97 pp [0.49, 1.49]. [Paired estimates](results/contrasts.csv)

## Results at matched cost

| Population | Questions | Weighted tokens per question | Random (%) | Gateway (%) | Handoff (%) | Combined (%) | Combined − random (pp), 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MATH | 4,500 | 1,770.6 | 64.56 | 66.91 | 66.39 | 66.83 | +2.27 [1.58, 2.95] |
| GSM8K | 3,473 | 817.0 | 89.83 | 91.07 | 91.46 | 92.04 | +2.21 [1.66, 2.78] |
| MATH reserve | 477 | 1,717.4 | 69.48 | 72.17 | 70.48 | 71.57 | +2.09 [0.07, 3.98] |
| Numina | 2,400 | 2,216.7 | 46.06 | 47.97 | 47.42 | 47.92 | +1.86 [0.92, 2.79] |

Each RL estimate averages five training seeds (6101–6105). We selected the training mix after comparing the five RL recipes. Its combined policy had the highest observed accuracy on historical MATH, historical GSM8K and the unused MATH reserve. On Numina, the registered primary population, the importance-corrected recipe ranked first (48.54%). This selection makes the comparisons exploratory. [Original study and all recipes](https://github.com/alpha9centauri/deeprl10703/blob/fc78a1d562746a0ec21484e33971d3409dcd1c51/experiments/gateway_handoff/DIVERSE_RESULTS.md)

| Population | Supervised combined (%) | Combined − supervised combined (pp), 95% CI | Combined − gateway (pp), 95% CI |
| --- | ---: | ---: | ---: |
| MATH | 66.49 | +0.34 [−0.17, 0.85] | −0.08 [−0.74, 0.58] |
| GSM8K | 91.47 | +0.58 [0.10, 1.05] | +0.97 [0.49, 1.49] |
| MATH reserve | 71.45 | +0.12 [−1.40, 1.50] | −0.60 [−2.57, 1.37] |
| Numina | 48.38 | −0.46 [−1.07, 0.20] | −0.06 [−1.03, 0.92] |

The supervised worker-state policy explains much of the gain over random routing. For the gateway alone, the RL–supervised interval includes zero on every population. GSM8K gives the clearest evidence for combining the gateway and handoff. There the combined policy also gained 0.58 pp [0.18, 0.95] over handoff alone. [Operating points](results/operating-points.csv) · [Per-seed routes and fixed-threshold results](results/per-seed.csv) · [Direct workers](results/workers.csv)

![Paired accuracy differences with pointwise 95% bootstrap intervals. The left panel compares each RL policy with random routing. The right panel compares the combined policy with the gateway and the supervised combined policy.](figures/paired-routing.png)

[Vector figure](figures/paired-routing.pdf) · [LaTeX table](results/accuracy.tex)

## Policy and training

- **Gateway.** Laya reads the question. A second input uses 32 principal components from the frozen 1.5B worker's final prompt-token state. The gateway chooses the 1.5B or 7B worker before either generates an answer.
- **Handoff.** The 1.5B worker starts every problem. An unfinished attempt reaches a second actor at token 256. Laya reads the question and prefix. The actor also receives the prompt state and three windows of worker hidden states and token surprisal. It chooses whether to continue or restart with 7B on the original question.
- **Combined.** The gateway acts first. Only unfinished attempts that start with 1.5B can reach the handoff. The two actors train separately. Training the gateway values a direct 1.5B completion even though the combined policy can later switch workers.

Both actors use the 421M-parameter Laya Transformer. We tune rank-eight adapters in its final four blocks, its option scorer, and a 32-unit GELU network for worker state. The gateway updates 1,184,834 parameters. The checkpoint updates 1,188,098. The supervised initializer estimates worker correctness and incremental cost from 2,000 MATH warm-up cases. Of those, 1,838 reach the checkpoint. The Laya adapters start from a supervised MATH/GSM8K checkpoint.

Each actor uses 192 AdamW updates of 16 examples. The 75/25 sampler draws uniformly within each domain from 500 MATH and 500 GSM8K questions. Checkpoint draws use only eligible attempts. Both workers answered each training question, so both actions have observed returns. With $r_a = y_a - 0.143605798\,c_a/2210.64$, the objective is

$$
\max_\theta\; \mathbb{E}_{x}\!\left[\sum_a \pi_\theta(a\mid x) r_a(x)
-0.02\,D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_0(\cdot\mid x)\right)\right].
$$

Here $y_a$ is binary correctness, $c_a$ is weighted output cost, and $\pi_0$ is the supervised policy. The actor adds a learned worker-state correction and one quarter of the change in Laya's option logit to the supervised logit. [Training code](train.py) · [Original sampling and training implementation](https://github.com/alpha9centauri/deeprl10703/blob/fc78a1d562746a0ec21484e33971d3409dcd1c51/experiments/gateway_handoff/mix_train.py)

## Evaluation

The frozen Qwen2.5-Instruct workers use greedy decoding and a 2,048-token cap. One 1.5B output token costs one unit. One 7B token costs five. A late restart also spends 256 small-worker tokens. The metric excludes prompt prefill and controller inference. The random baseline sends every question to 7B with the same probability, set to match the target cost.

Each target equals 56.5% of that population's direct 7B cost. The threshold grids use 1,000 MATH development questions for both MATH evaluations and GSM8K, and 600 Numina development questions for Numina. The combined gateway routes the top 20% of development scores to 7B. The checkpoint grid uses eligible questions that pass the gateway. The study froze the thresholds before held-out scoring. [Original freeze](https://github.com/alpha9centauri/deeprl10703/commit/176aaa847066d561fcb87d748d6eb64b409db8a9)

We match cost by mixing two adjacent frozen thresholds using evaluation costs alone. A single deployment threshold can spend a different amount after transfer. On GSM8K, the fixed combined rule used 1,088.1 units per question. The matched-cost estimate uses 817.0. We recompute the budget and interpolation in 5,000 paired resamples of questions and training seeds. The percentile intervals are pointwise and conditional on the observed worker completions. They do not adjust for recipe selection. [Frozen thresholds and SHA-256 digests](models/freeze.json)

## Reproduce the results

From the repository root, rebuild the tables and figure on CPU with NumPy and Matplotlib. The original analysis used NumPy 2.3.5 and Matplotlib 3.11.2.

```sh
study=experiments/worker_state_router
OPENBLAS_NUM_THREADS=4 python "$study/evaluate.py"
python "$study/figure.py"
```

The four evaluation archives contain question IDs, worker outcomes and policy scores. The outcome columns are 1.5B correctness, 7B correctness, 1.5B output tokens and 7B output tokens. The RL score arrays use the seed order in the freeze. The supervised arrays have one score per question. CSV accuracies, differences and intervals use fractions.

For inference or refitting, use Python 3.11, BF16-capable CUDA, PyTorch 2.8.0, Transformers 4.57.6 and Laya 0.4.35. Install Laya with `--no-deps` in the policy environment. Cache the two pinned public models before running either command. [Original environment setup](https://github.com/alpha9centauri/deeprl10703/blob/fc78a1d562746a0ec21484e33971d3409dcd1c51/experiments/gateway_handoff/README.md#reproduce-training)

```sh
python "$study/route.py" --mode gateway --seed 6101 --question 'What is the sum of the first ten squares?'
python "$study/train.py" --seed 6101 --stage entry --cache-dir runs/router-features --output runs/router-refit/6101-entry.pt
```

For a combined decision, set `--mode combined`. If the result is `start_small`, run 1.5B. If it finishes by token 256, return its answer. Otherwise pass the same question and the first 256 emitted token IDs in a JSON file via `--prefix-ids`. The command uses the fixed deployment threshold. Use `--calibration numina` for the external Numina rule.

Each seed archive contains the fitted entry actor, checkpoint actor and supervised Laya reference. The worker-state file contains the fitted projections, scales and supervised coefficients. Refitting uses the recorded draws, paired worker outcomes, projected states and warm reference logits. Use `--stage checkpoint` to refit the late actor. The full study archive contains the worker generations and preprocessing code. [Original experiment archive](https://github.com/alpha9centauri/deeprl10703/tree/fc78a1d562746a0ec21484e33971d3409dcd1c51/experiments/gateway_handoff)

We replayed seed 6101 on 64 Numina questions using their recorded 1.5B token IDs. All 64 fixed-threshold decisions agreed with the cached decisions. The mean absolute logit difference was 0.036 at entry and 0.027 at the checkpoint. A local entry refit produced small numerical differences from the archived weights. All published results use the original weights and scores. [Decision replay](results/decision-replay.json)
