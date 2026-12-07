# What did RL change in the gateway?

The worker-informed gateway learned to buy fewer 7B answers. Its cost-penalized reward rose on training and development. At a common output budget, its accuracy was 67.39% on the 3,494-question MATH follow-up. Its supervised worker probe scored 67.66% and random routing scored 65.22%. The paired gateway-minus-probe estimate was −0.27 percentage points (pp), with a 95% interval of [−0.72, +0.18]. In the original Laya-only experiment, RL changed accuracy by +0.08 pp [−0.06, +0.22] relative to its own supervised initialization. [Published comparisons](RESULTS.md)

## What the reward bought

The gateway maximized expected correctness minus $0.3$ times normalized worker cost, with a KL penalty of $0.02$ relative to its starting policy. On 831 of the 1,000 distinct RL problems, both workers had the same correctness and 7B cost more. Only 7B solved 152 problems. Only 1.5B solved 17. Each seed used 800 draws with replacement, averaging 521 distinct problems, including 353 distinct MATH problems.

| Raw stochastic gateway on MATH development | 7B use (%) | Expected accuracy (%) | Cost per question | Training objective per question |
| --- | ---: | ---: | ---: | ---: |
| Worker probe at initialization | 43.65 | 72.85 | 1,835.1 | 0.4795 |
| After fixed-price RL | 28.97 | 69.62 | 1,442.0 | 0.4991 |

All five seeds increased the regularized objective on their training draws and on MATH development. The primary evaluation used 56.5% of direct 7B cost, or 1,771.7 units on development. Applying that budget separately to each gateway removes the direct benefit of saving tokens. Accuracy then depends on which questions get the larger worker. On the follow-up, the learned gateway's ranking had mean Spearman correlation 0.945 with the probe's ranking. [Objective, draws, and scores by seed](results/training-audit.json)

## Where the second decision helped

The original two-stage policy can reconsider if 1.5B is still generating after 256 tokens. A switch pays for those tokens and starts 7B on the original problem. During training, the late decision's reward gradient scales with the probability of reaching it, $(1-p_{\mathrm{entry}})\,\mathbf{1}[T_s>256]$. On the follow-up, the gateway alone sent 37.86% of questions to 7B. The combined policy sent 33.04% at entry and 4.73% at the checkpoint. Both spent 1,847.7 weighted output tokens per question.

| Net correct answers per 100 follow-up questions, relative to always using 1.5B | Entry switches | Late switches | Total gain (pp) |
| --- | ---: | ---: | ---: |
| Gateway alone | +10.86 | 0.00 | +10.86 |
| Gateway and checkpoint | +9.40 | +1.44 | +10.84 |
| Combined minus gateway | −1.46 | +1.44 | −0.02 |

Late switches rescued 1.62 answers per 100 questions and spoiled 0.18, on average. They added 159.2 cost units per question relative to finishing with 1.5B on the same retained cases. A retrospective control kept the same early decisions and late spend, then ranked reachable cases with just the question-level probe. It recovered +1.54 net answers per 100. Spending that late budget uniformly across reachable cases recovered +0.91. The learned early and late scores shared the worker probe and had mean rank correlation 0.890 among eligible cases. The registered combined-minus-gateway interval was [−0.38, +0.33] pp. On the original 4,500-question Laya-only test, the checkpoint fired on 28.06% of all questions and the combined-minus-gateway difference was −0.11 pp [−0.91, +0.69]. [Stage-by-stage replay](results/training-audit.json)

![Late rescue accounting and development interventions](results/training-diagnostic.png)

**Figure 1.** Left, net contribution from changing the early and late routes on the published follow-up. Right, exploratory development comparisons at equal cost. The table below identifies each control. [Vector PDF](results/training-diagnostic.pdf)

## Two corrective experiments

These pilots use the original 1,000 MATH development questions. Each score cutoff was fit on the opposite half of development. All comparisons share worker outcomes and use 1,771.7 cost units per question. The pointwise 95% intervals use 5,000 paired question-and-seed resamples conditional on the fitted policies and cutoffs. The separate checkpoint heads share one deterministic fit across gateway seeds. The published test results informed the diagnosis. [Pilot designs](DIAGNOSTIC_PLAN.md)

| Change | Comparison | Accuracy difference (pp) | Paired 95% interval (pp) |
| --- | --- | ---: | ---: |
| Train Laya at the target budget | Budget-constrained versus fixed-price gateway RL | +0.01 | [−0.89, +0.91] |
| Fit the late cutoff on reachable cases | Same combined model, conditional versus original cutoff | −0.31 | [−1.17, +0.37] |
| Give a separate checkpoint the worker's prefix state | Combined, prefix-informed versus prompt-only checkpoint | +0.94 | [−0.05, +2.07] |
| Compare the new combined policy with gateway alone | Prefix-informed checkpoint plus a fixed Laya entry gateway | +0.22 | [−1.02, +1.55] |

**Gateway.** The budget-constrained run used the same initial model, five seeds, batches, and 100 updates. It adjusted the price and intercept on the training draws every ten updates. The initial mean price was 0.144, compared with the original fixed 0.300. Development cost rose to 1,870.2 and raw accuracy to 73.11%. Once both systems spent the same amount, accuracy was 73.35% versus 73.34%. Changing the price corrected much of the raw spending difference. The quality of question selection remained similar. [Budget pilot](results/budget-pilot.json)

**Checkpoint.** The original rule fit its late cutoff on all eligible cases, including questions sent to 7B at entry. Fitting it on only reachable cases increased late switching from 4.95% to 15.43% on development. We also trained separate checkpoint policies on 1,838 eligible MATH warm-up questions and all 456 eligible MATH RL questions. Both knew the prompt and that 1.5B had reached token 256. The prefix-informed policy also saw its mean hidden state and token surprisal near the checkpoint. With identical entry decisions, this reached 73.56% versus 72.61% for the prompt-only policy. Gateway alone scored 73.34%. With every question starting small, the prefix features gained +1.24 pp [−0.12, +2.55]. Updating the new combined checkpoint with RL added +0.13 pp [−0.69, +1.15] over its supervised initialization. These estimates motivate testing worker-state information on new questions. They leave the incremental benefit of the checkpoint and of RL uncertain. [Checkpoint pilot](results/prefix-pilot.json)

The pilots replay existing worker completions. The cost metric covers emitted worker tokens. A live system would also pay for controller calls and worker-state access.
