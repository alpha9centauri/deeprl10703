# Can a router learn when the smaller worker should keep a question?

**The trained gateway beat random routing on 2,400 new Numina questions.** At the same output cost, the outcome-enriched gateway gained 1.76 percentage points (pp) over random [0.84, 2.73]. The combined policy gained 2.21 pp [1.29, 3.11]. The supervised initializer already achieved similar accuracy. The generation trajectory helped identify which worker would win, but the four registered comparisons leave uncertainty about how much the RL router benefited from the extra state, training diversity or second decision. [Poster figure](results/diversity/diverse-routing.pdf) · [Research note](paper.pdf)

## Primary routing results

| Training recipe | Gateway alone (%) | Handoff alone (%) | Gateway + handoff (%) |
| --- | ---: | ---: | ---: |
| Supervised initializer | 47.82 | 48.20 | 48.38 |
| RL, historical MATH/GSM8K mix | 47.97 | 47.42 | 47.92 |
| RL, historical mix with outcome enrichment | 48.08 | 47.63 | 48.18 |
| RL, expanded mix with uniform sampling | 48.27 | 48.20 | 48.46 |
| RL, expanded mix with outcome enrichment | 47.82 | 47.93 | 48.27 |
| RL, same enriched draws with importance correction | 48.46 | 48.17 | 48.54 |

All entries use 2,216.7 weighted output tokens per question. Random routing scored 46.06%. Direct 1.5B scored 37.63% at 803.3 units and direct 7B scored 56.25% at 3,923.3 units. We average the RL policies over five seeds. The corrected recipe had the highest observed combined accuracy. Its advantage over uniform expanded sampling was +0.09 pp [−0.28, +0.46]. The outcome-enriched combined policy differed from the supervised combined initializer by −0.11 pp [−0.99, +0.78]. [Operating points](results/diversity/operating-points.csv) · [Paired contrasts](results/diversity/contrasts.csv)

The supervised and enriched RL gateways both round to 47.82% (paired difference +0.003 pp [−0.87, +0.90]). Holding the trained gateway fixed and using the supervised checkpoint gave 48.50%. Training that checkpoint with the enriched RL objective changed accuracy by −0.23 pp [−1.03, +0.58]. Both comparisons isolate the additional contribution of RL from the worker-specific supervision shared by the policies. Comparisons against random routing and the initializer are secondary and use pointwise intervals.

| Registered contrast on Numina | Difference (pp) | Paired 95% interval (pp) | Holm-adjusted *p* |
| --- | ---: | ---: | ---: |
| Enriched − uniform sampling on the expanded pool, combined | −0.19 | [−0.80, +0.43] | 0.963 |
| Expanded − historical pool, uniform sampling, combined | +0.54 | [−0.16, +1.25] | 0.520 |
| Trajectory − prompt-state checkpoint, identical enriched gateway | +0.31 | [−0.43, +1.06] | 0.963 |
| Gateway + handoff − gateway alone, outcome-enriched | +0.44 | [−0.41, +1.31] | 0.963 |

The combined policy sent 20.85% of questions directly to 7B and restarted another 26.82% at token 256. For every 100 questions, the late restarts rescued 6.22 answers and spoiled 0.61. They contributed 5.61 net correct answers. Compared with the gateway alone, allocating budget to the checkpoint gave up 5.17 net correct answers at entry. That accounts for the +0.44 pp combined gain. Combined minus handoff alone was +0.34 pp [−0.13, +0.81]. A development-selected 30% early threshold gave 48.23%. [Stage outcomes and frozen deployment points](results/diversity/results-mixtest.json)

The enriched combined router delegated on 54.4% of 7B-only successes, 37.6% of 1.5B-only successes and 41.9% of cases both workers missed. A selector given both final correctness labels and lengths could score 59.33% within the same budget. Holding the trained early choices fixed, a checkpoint with that information could reach 58.26%. These are upper bounds using information unavailable at decision time. In a separate scoring sensitivity, requiring the final balanced box to contain the answer preserved the paired correctness category on 2,383 of 2,400 questions. All four primary point estimates retained their signs and moved by less than 0.07 pp. [Oracle bounds](results/diversity/oracle-bounds.csv) · [Final-box sensitivity](results/diversity/scoring-sensitivity.json)

## Transfer to the project's handoff benchmarks

The table reports accuracy (%) at the common budget within each population. The three RL columns use the outcome-enriched actors. The original MATH development questions set all thresholds for these secondary evaluations. Intervals for these additional contrasts are pointwise.

| Population | Budget | Random | Gateway | Handoff | Combined | Supervised combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unused MATH reserve (477) | 1,717.4 | 69.48 | 70.70 | 69.54 | 69.86 | 71.45 |
| Historical MATH (4,500) | 1,770.6 | 64.56 | 66.01 | 65.54 | 66.16 | 66.49 |
| Historical GSM8K (3,473) | 817.0 | 89.83 | 90.71 | 90.58 | 90.78 | 91.47 |

On the unused MATH reserve, enrichment lowered combined accuracy by 1.45 pp [−2.98, −0.03] relative to uniform expanded sampling. On historical MATH the corresponding difference was −0.49 pp [−0.99, +0.04]. The enriched historical-MATH gateway also lost 0.85 pp [−1.39, −0.35] relative to the uniform-expanded gateway. Importance correction recovered an entry accuracy of 66.90%, close to uniform sampling's 66.85%. On the same 4,500 questions, the earlier question-only Laya gateway had scored 64.38%, and the new supervised worker-state gateway reached 66.77%. [Historical MATH results](results/diversity/results-test.json) · [Unused reserve results](results/diversity/results-reserve.json) · [Earlier project comparisons](RESULTS.md)

On GSM8K, uniform expanded training scored 91.77% combined, compared with 90.78% for unweighted enrichment (−0.99 pp [−1.48, −0.51]) and 91.61% with importance correction. The historical 75/25 MATH/GSM8K mixture gave the highest combined point estimate there, 92.04%. Adding a checkpoint to the enriched GSM8K gateway changed accuracy by +0.07 pp [−0.60, +0.78]. Taken together, these comparisons favor preserving the frequency of worker outcomes in the RL objective. The trajectory carries information about which worker will win on Numina, and the value of this information for routing varies across populations. [GSM8K results](results/diversity/results-transfer.json) · [Full comparison table](results/diversity/contrasts.csv)

## Training population

The original handoff sampled 75% MATH and 25% GSM8K from 500 reinforcement-learning (RL) questions in each domain. Both workers gave the same correctness outcome on 831 of those 1,000 questions. In particular, just three GSM8K questions were solved only by the 1.5B worker. We retained that mixture as a control and collected paired greedy completions for 5,000 new training questions from five NuminaMath sources. The training quotas cover a wide range of difficulty. The primary development and evaluation sets were sampled first at their natural source frequencies among eligible numeric-answer questions. [Original handoff protocol](https://github.com/alpha9centauri/deeprl10703/blob/603fa98ad40f1af7a1662716fbbc2de5039afb20/handoff-rl/PREREG_final2.md) · [NuminaMath-1.5](https://huggingface.co/datasets/project-numina/NuminaMath-1.5/tree/1b05109f9e5c1ad06c0663519502416c30b300f8) · [Question selection and overlap screening](DIVERSITY_PROTOCOL.md)

| New training source | Questions | 1.5B accuracy (%) | 7B accuracy (%) | Only 1.5B correct | Only 7B correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| AMC/AIME | 550 | 7.27 | 23.45 | 6 | 95 |
| AoPS Forum | 1,100 | 12.45 | 26.18 | 35 | 186 |
| Chinese contest | 1,100 | 15.36 | 35.55 | 30 | 252 |
| Chinese K–12 | 1,100 | 58.00 | 74.36 | 33 | 213 |
| Olympiads | 1,150 | 18.78 | 38.61 | 40 | 268 |
| All new training questions | 5,000 | 24.00 | 41.40 | 144 | 1,014 |

Each question has one greedy answer per worker. Only 7B solved 1,014 of the new training questions. Only 1.5B solved 144. Both solved 1,056 and both missed 2,786. The expanded sampler drew 25% MATH, 50% Numina and 25% GSM8K. The enriched sampler retained those domain shares and oversampled the four paired outcomes within each domain. This increased disagreement from 19.90% to 35.12% of entry draws, and small-only successes from 2.21% to 13.91%. It reduced the number of distinct questions per seed from 2,114 to 1,970 across 3,072 draws. A stricter final-box parser preserved 390 of 400 audited training labels, including 92 of 100 small-only successes. This audit sampled equally across the four outcome categories. [Training populations](results/diversity/training-sources.csv) · [Sample composition and effective sample size](results/diversity/sampling.csv) · [Scoring sensitivity](results/diversity/box-audit.json)

The historical-to-expanded comparison changes both source composition and pool size. Enrichment on the expanded pool isolates the effect of changing the sampling probabilities. It raises the average number of distinct small-only successes seen by an entry actor from 48 to 131. Applying the same procedure to the historical pool exposes only 17 such cases. Its combined-accuracy gain there was +0.27 pp [−0.54, +1.08]. The estimated difference in enrichment effects between the expanded and historical pools was −0.45 pp [−1.30, +0.38]. A third expanded arm reuses each enriched draw and weights its loss by the uniform-to-enriched probability ratio. Its mean effective sample size is 2,509 of 3,072 draws.

Enrichment also changes what the actor treats as a typical question. Before threshold calibration, the mean probability of selecting 7B at entry on the 600 Numina development questions was 33.2% under uniform sampling, 9.7% under enrichment and 34.1% with importance correction. Their raw accuracies were 46.39%, 41.59% and 46.60% at 1,818, 1,084 and 1,843 output units, respectively. Their mean regularized rewards on this naturally sampled development set were 0.3453, 0.3394 and 0.3458 at the training price. Changing the four outcome frequencies shifted the gateway toward 1.5B. The primary holdout comparisons give each recipe the same budget. [Development rewards, costs and KL penalties](results/diversity/development-objectives.csv)

## What the policies could observe

The gateway sees the question and the small worker's hidden state after reading it. At token 256, a separate Laya handoff policy can finish with 1.5B or restart 7B on the original question. The project's earlier native handoff trained the small worker to emit a handoff marker at variable times. The fixed checkpoint here keeps the decision time and worker generations common across routing policies. All three checkpoint policies see the same prefix text through Laya. Their extra worker inputs differ. The prompt-state control gets the small worker's original prompt representation. The last-window policy also gets its mean hidden state and token surprisal near token 256. The trajectory policy additionally measures two earlier windows ending at tokens 64 and 128. The early routing decisions are identical across these three comparisons. [Historical handoff comparison](RESULTS.md)

The supervised initializer estimates both workers' correctness and extra output cost. Its worker-state projections and predictors use 2,000 MATH warm-up questions at entry and the 1,838 eligible cases at the checkpoint. The Laya backbone starts from the project's earlier MATH/GSM8K supervised warm-up. RL trains rank-eight adapters in the last four blocks of the 421M Laya decision Transformer, its option scorer and a 32-unit worker-state head. The entry and trajectory actors update 1,184,834 and 1,188,098 parameters, respectively. Their two actions have observed rewards because we ran both workers. We optimize their exact expected correctness minus weighted cost with a KL penalty to the initializer. Each actor uses 192 minibatches of 16 examples. Five seeds give 60 trained actors across entry, checkpoint and controls. The checkpoint trains on all eligible examples, including examples that a trained gateway might route early. [Training implementation](mix_train.py) · [Representation and supervised initializer](mix_native.py) · [Registered design](DIVERSITY_PROTOCOL.md)

The combined system chains these two separately trained actors. At entry, the training reward for starting small uses the direct 1.5B completion. Learning the value of starting small specifically to inspect the prefix would require training the entry action on the downstream checkpoint policy's return. The combined results quantify the two-stage system specified here.

## Evaluation

All systems use the same workers, 2,048-token generation cap and scorer. Each population has its own budget of 56.5% of its direct 7B weighted output cost. One generated 1.5B token costs one unit and one 7B token costs five. A late restart pays the 256 small-worker tokens already generated. For the registered combined system, the entry threshold routes 20% of development questions to 7B. The late threshold is calibrated on reachable cases. Final comparisons interpolate adjacent frozen policies using evaluation costs alone. Intervals resample paired questions and training seeds 5,000 times. The four primary Numina comparisons use Holm adjustment.

The primary holdout contains 2,400 previously unused Numina questions, including 1,230 Chinese K–12 and 883 Olympiad problems. Secondary populations are 477 unused MATH development questions, the historical 4,500-question MATH test and 3,473 historical GSM8K questions. All reported comparisons within a population use exactly the same worker completions. Source screening checks overlap with project questions. Possible exposure during worker pretraining remains unknown. The cost metric excludes the controller and the small worker's prompt prefill. [Selection manifest](results/diversity/source.json) · [Frozen policies and development thresholds](results/diversity/freeze.json)

## What information did the worker state add?

On the primary holdout, 2,301 small-worker attempts reached token 256. Exactly one worker solved 579 of those questions. Using supervised probes fit only on the original MATH warm-up, we ranked these discordant cases by predicted 7B correctness minus predicted 1.5B correctness. AUC measures how often a 7B-only success ranks above a 1.5B-only success. The full trajectory raised AUC from 0.527 to 0.605, a difference of +0.078 with a paired 95% interval of [+0.005, +0.148]. This secondary interval resamples questions within each winning-worker group and conditions on the fitted probes.

| Information added to the prompt state | 1.5B Brier score ↓ | 7B Brier score ↓ | AUC on disagreements ↑ |
| --- | ---: | ---: | ---: |
| Prompt state alone | 0.2075 | 0.2114 | 0.527 |
| Token surprisal, three windows | 0.1956 | 0.2068 | 0.562 |
| Hidden states, three windows | 0.1946 | 0.2144 | 0.591 |
| Hidden states and token surprisal | 0.1949 | 0.2129 | 0.605 |

Token surprisal improved the Brier score for each worker on Numina. The full representation improved 1.5B's score by 0.0126 [0.0052, 0.0201]. Its estimated change for 7B was smaller and uncertain. The trajectory's disagreement AUC was 0.548 on the MATH reserve, 0.491 on historical MATH and 0.586 on GSM8K. All three secondary intervals for the change over the prompt included zero. [Per-population probe estimates](results/diversity/worker-state-probes.csv) · [Worker-state figure](results/diversity/worker-state-signals.pdf)

## Artifacts and compute

The release contains the selected questions, worker outputs, projected worker states, per-question scores from all 60 trained actors, training draws, and one seed's weights for every training condition. The five supervised Laya starting checkpoints are also included. The raw outputs and trained weights have SHA-256 manifests. [Reproduction instructions](README.md#reproduce-the-diverse-rl-study) · [Release manifest](results/diversity/provenance.json) · [Training records](results/diversity/training.json.gz)

All 8,185 eligible prefixes across the new data decoded to the start of their recorded 1.5B completions. On 64 randomly selected Numina evaluation questions, we recomputed Qwen states and Laya scores one question at a time from the recorded inputs. The fixed deployment rule reproduced all 64 cached decisions, comprising 35 small completions, nine immediate delegations and 20 late restarts. The mean absolute logit differences were 0.044 at entry and 0.041 across the 60 eligible checkpoints. This replay checks the controller on observed inputs. [Decisions and numerical errors](results/diversity/state-replay.json)

The Modal app generated 16,954 worker completions for 8,477 questions using A10G and L40S GPUs. Modal metered $2.89. The workspace showed $0.00 billed after credits and allowances, and the app stopped with zero running containers. A local RTX 4070 handled policy training and scoring. [Modal receipt](results/diversity/billing.json)
