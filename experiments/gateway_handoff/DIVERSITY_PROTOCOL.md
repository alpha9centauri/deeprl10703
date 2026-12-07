# Worker-state routing with diverse paired rewards

This experiment follows the worker-state development pilot. Its primary population consists of previously unused problems with numeric answers from NuminaMath-1.5. A second evaluation uses the unused portion of the project's MATH development partition. The previous 4,500-question MATH test is a historical replication. The selections use question text and source metadata before the workers generate any answers. [NuminaMath-1.5 data card](https://huggingface.co/datasets/project-numina/NuminaMath-1.5)

## Questions and training distributions

Use all three pinned Numina shards. Keep non-synthetic math word problems with positive problem and solution validity flags, scalar numeric gold answers, and 25–2,200 characters. Screen for image references. Exclude exact question matches and five-token shingle Jaccard overlap of at least 0.65 with the project's MATH and GSM8K sets and with earlier selected questions. Draw 2,400 evaluation and 600 development problems in a seeded random order across five eligible sources. Draw the training quotas in the same order: 550 AMC/AIME, 1,100 AoPS Forum, 1,100 Chinese contest, 1,100 Chinese K–12 and 1,150 Olympiad problems. The overlap and answer filters left fewer than 1,000 AMC/AIME rows. Screen the 500 candidate MATH reserve questions against the other project questions. Record realized counts and hashes.

Keep the existing supervised warm-up data disjoint from RL. Compare four RL sampling distributions with identical update counts, optimizers and relative domain weights across the expanded arms.

| Arm | Domain shares | Sampling within a domain |
| --- | --- | --- |
| Historical mix | 75% MATH, 25% GSM8K | Uniform on the original 500 + 500 RL cases |
| Expanded | 25% original MATH, 50% new Numina, 25% GSM8K | Uniform on each domain |
| Outcome-enriched | Same expanded domain shares | Half the probability mass is uniform on questions. Half is uniform across the observed four correctness cells, then uniform within each cell. |
| Importance-corrected | Same realized enriched draws | Weight each loss by the original within-domain probability divided by the enriched sampling probability. |

The four cells are both correct, only 7B correct, only 1.5B correct, and both wrong. The checkpoint sampler uses the distribution conditional on 1.5B reaching token 256. Record realized counts, distinct questions, both worker accuracies and importance-weight effective sample sizes for each seed. Test populations keep their own observed outcome frequencies.

## Decision policies

Use the same frozen Qwen2.5 1.5B and 7B workers, greedy decoding, box scorer, 2,048-token output cap and restart action as the original handoff. Both controllers start with independently fitted correctness and cost predictions from the 2,000 original MATH warm-up cases (eligible cases for the checkpoint). Fit principal components and feature scales on the relevant warm-up cases only.

Fit an entry actor and a checkpoint actor separately. Each has the existing 421M classic Laya backbone with trainable rank-eight adapters in its last four blocks and its trainable option scorer. Add a 32-unit GELU residual on the small worker's standardized state features. Initialize its output layer to zero. Add 0.25 times the change in Laya's option logit relative to its saved warm-up checkpoint. The entry actor reads the question and small-worker prompt state. All checkpoint actors read the question and emitted prefix through Laya.

- The prompt-state control gives the checkpoint the worker's prompt state. The last-window model also receives the mean worker hidden state and mean and standard deviation of emitted-token surprisal over tokens 225–256.
- The trajectory model adds the same measurements at tokens 33–64 and 97–128. Each hidden-state block contributes 32 principal components. Short completions return directly from 1.5B.
- Train entry and trajectory actors in all four sampling arms. Train the prompt-state and last-window checkpoint ablations on the same enriched checkpoint draws. Hold entry decisions fixed across the three worker-state ablations.
- Use seeds 6101–6105. Each actor gets 192 AdamW updates of 16 examples. Use learning rates of 0.0001 for Laya and 0.001 for the new state residual. Clip the joint gradient norm at 1. Use the exact two-action expected reward, KL coefficient 0.02 and the previous training-only price of 0.143605798 per 2,210.64 weighted tokens. The late reward includes the 256-token restart cost. Train the checkpoint on all eligible sampled cases, independently of the entry actor.

## Evaluation and uncertainty

Use the final update for every seed. Thresholds come from 600 Numina development problems for the external evaluation and from the original 1,000 MATH development problems for both MATH evaluations. Freeze models and threshold grids before scoring new test answers. The common budget equals 56.5% of each population's direct 7B weighted output cost. Report gateway alone, handoff alone and their composition. For the combined policy, send the top 20% of calibration entry scores directly to 7B. Fit the late grid among eligible retained cases. Mix adjacent frozen policies using held-out costs alone. Also compare with blind routing and the supervised initializer.

The four registered primary contrasts on Numina are (1) enriched versus uniform-expanded combined, (2) uniform-expanded versus historical-mix combined, (3) enriched trajectory versus enriched prompt-state combined, and (4) enriched combined versus enriched gateway alone. Use 5,000 paired question-and-seed bootstrap draws and Holm adjustment across these four comparisons. MATH, the last-window and importance-weight controls, RL versus the supervised initializer, and all other comparisons are secondary. Report pointwise intervals, stage usage and net rescues. This design estimates performance on the selected numeric-answer population, conditional on the frozen worker outputs.

Also evaluate transfer on the historical 3,473-question GSM8K bank. Use the MATH development cutoffs, as in the original handoff study. This secondary comparison measures behavior on the easier source, where the original RL pool contains only three 1.5B-only successes. Describe accuracy by source and switching on each correctness cell at the population-wide matched cost.

As a secondary deployment rule, allow the enriched system to choose how often to act early. Compare gateway alone, checkpoint alone, and fixed early fractions of 10%, 20%, and 30% on development. Choose the highest mean matched accuracy across seeds, with ties broken in that order. This flexible rule permits all-small and direct-7B endpoints. Freeze its choice separately for each development population. The primary comparisons retain the fixed 20% rule.

To complete a two-by-two comparison, also apply the same four-cell enrichment to the historical 75/25 pool. This secondary control tests the effect of repeating the original pool's rare cases. Estimate the interaction as the enriched-minus-uniform accuracy change on expanded data minus the same change on the historical pool. This addition preceded fitting the expanded actors and opening evaluation outcomes.

Use supervised probes to identify the information in the checkpoint representation. Hold the 1,838 eligible MATH warm-up cases and the fitting procedure fixed. Compare the prompt, prompt plus six surprisal summaries, prompt plus the three hidden-state windows, and their combination. Also retain the last-window control. For each worker report held-out correctness AUC and Brier score. Report gain-ranking AUC on problems exactly one worker solves and 5,000 paired question bootstrap intervals for Brier improvement over the prompt. These diagnostics use eligible questions and fixed probes.
