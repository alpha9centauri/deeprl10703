# Gateway training diagnostic

This exploratory pilot follows both published MATH evaluations. It asks whether training for accuracy at the evaluation budget improves a worker-informed Laya gateway. A separate check measures the effect of fitting checkpoint thresholds on the questions that can reach the checkpoint.

## Budget-constrained gateway

Keep the worker probe, Laya initialization, residual scale, optimizer, KL coefficient, five seeds, and all 100 batches of eight questions from the worker-informed experiment. For each seed, use its original 800 draws, with their original repetitions, to estimate two scalar quantities every ten updates. These additional forward passes use only the training draws.

Let the delegation probability be $p_i=\sigma(z_i+b)$. Set the shared intercept $b$ so expected training cost equals 56.5% of direct 7B cost. Use the intercept of the initial policy to define the budget-matched KL reference $p_{0i}$. Write $g_i=y_{bi}-y_{si}$ and $d_i=(5T_{bi}-T_{si})/2210.64$. At each refresh, use the marginal price

$$
\mu = \frac{\sum_i p_i(1-p_i)\left[g_i-0.02\left(\operatorname{logit}p_i-\operatorname{logit}p_{0i}\right)\right]}{\sum_i p_i(1-p_i)d_i}.
$$

This price accounts for the change in the intercept when differentiating the objective at fixed expected cost. Use the usual exact action expectation with this price for the next ten updates. Refit the intercept on the training draws after the final update. The evaluation uses this final policy for every seed.

## Evaluation

Use the original 1,000 MATH development questions for this pilot. The published test cohorts have already informed the diagnosis. Restrict new policy comparisons to development. The original threshold and checkpoint selection also used this development population, so the pilot cannot establish an independent replication.

- Compare the budget-constrained gateway, fixed-price gateway, and unmodified worker probe on the same worker outputs. Report both the raw stochastic policy and accuracy at the common budget.
- For the two-stage check, keep the published combined model. Fit each checkpoint cutoff on eligible questions retained at entry. Compare this rule with the original cutoff fit on all eligible questions. Keep the original grid and equal split between decision times.
- Use two equal, complementary development folds from permutation seed 73114. Estimate score cutoffs on one fold and apply them to the other. Pool the resulting per-question decisions and mix adjacent grid points using only costs. Use 5,000 paired question-and-seed bootstrap samples with seed 73115. Report pointwise intervals conditional on the fitted cutoffs.
- In the existing follow-up, replay the published operating point. Attribute rescues, harms, and spend to early and late decisions. These are retrospective descriptions of the frozen system.

## Additional checkpoint information experiment

The budget-constrained pilot finished before this experiment. The next question is whether the small worker's internal state helps a separate checkpoint policy decide which answers to restart. Use the same 1,000 development questions and the same two folds. Keep the published worker-informed Laya gateway fixed.

- Train two checkpoint policies. Both see the small worker's prompt state and know it reached token 256. One also sees its mean hidden state over tokens 225–256 and the mean and standard deviation of the surprisal of those emitted tokens. Reconstruct these features from the archived first 256 token IDs.
- Use the eligible questions among the 2,000 MATH warm-up cases. Fit 32 principal components per hidden-state representation, scale the features, and estimate both workers' correctness with logistic regression ($C=1$). Estimate the additional normalized cost of a restart with ridge regression ($\alpha=32$). Use the mean initial marginal price from the preceding pilot's training draws.
- Standardize the predicted net advantage on the warm-up cases to initialize a binary policy. Fit a separate additive linear correction on every eligible question in the disjoint 500-question MATH RL pool. Use the exact expected paired reward, a KL coefficient of 0.02, and an L2 penalty of $0.05\lVert w\rVert^2/2$. Use L-BFGS for at most 50 iterations. Both policies get the same cases, rewards, and optimizer.
- For the combined policies, send the top 20% of entry scores on the calibration fold directly to 7B. Fit the late score grid on questions that reach the checkpoint. Evaluate on the opposite fold. Also evaluate both checkpoint policies with every question starting on 1.5B. Use the published gateway alone as the equal-cost entry baseline.
- Compare the prefix-informed and prompt-only checkpoint at the same entry decisions and cost. Compare the prefix-informed combined policy with the gateway alone and its own checkpoint initialization. Use the same paired bootstrap with seed 73116. These development comparisons remain exploratory.
