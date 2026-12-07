# Gateway routing and handoff on MATH

December 7, 2026. This protocol precedes fitting and evaluation of the new policies. The historical test aggregates and the original handoff checkpoint are public within the project.

## Question and policies

Does a gateway that can reconsider after seeing a small worker's attempt solve more problems at the same compute cost? Use one common pair of frozen Qwen2.5-Instruct workers (1.5B and 7B).

| Policy | Before generation | At 256 small-worker tokens |
| --- | --- | --- |
| Gateway alone | Choose 1.5B or 7B | Finish with the chosen worker |
| Handoff alone | Start 1.5B | Finish with 1.5B or restart 7B |
| Gateway and handoff | Choose 1.5B or 7B | If 1.5B is still running, finish with 1.5B or restart 7B |

Return an early small-worker answer immediately. The gateway observes only the question at entry. At the checkpoint it also sees the emitted prefix. The 7B receives only the original question. Charge the full 256 small tokens for every delayed restart. Include the historical native handoff checkpoint as a separate system comparison. Also evaluate the composition that sends gateway-selected small cases through the historical native handoff policy, using its per-question records.

## Environment

Use the original Week 5 question IDs, boxed-answer prompt, greedy decoding, 4,096 context and 2,048 output cap per worker. Use the repository's math-verify scorer. Prefer the original paired outputs. If these are missing, regenerate direct outcomes with vLLM 0.19.1. Record the hardware and software. The prefix and terminal small reward for each question must come from the same generation. Reuse the archived RQ2 test 7B reference. Keep the separate vLLM 0.21.0 archive identifiable. It can support a pilot with disjoint canonical training examples and development examples or an independent generation check.

The main warm-up uses the RQ2 pool of 2,000 training IDs per dataset selected with seed 40201. The typed action target makes a long native answer unnecessary. Keep the entire warm-up pool available and record the exact sample used. The remaining 500 MATH and 500 GSM8K training IDs form the disjoint RL pool. Sample that pool 75% MATH and 25% GSM8K. Select on the original 1,000 MATH development IDs with seed 40203. Evaluate on 4,500 MATH test questions after freezing the operating rules. If needed, prioritize the MATH main comparison over secondary GSM8K evaluation or a larger hyperparameter sweep.

## Post-training

Use classic English Laya (421M), revision ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5. Learn the option scorer and rank-eight adapters in the upper four encoder blocks. Warm up on the two worker actions with small-wrong/big-right as the positive label. Allow the prefix policy to learn from eligible small trajectories. Keep the worker weights fixed.

Let the worker rewards be r_s = y_s − λ T_s / C and r_b = y_b − λ 5 T_b / C. Use λ = 0.3 and C = 2,210.64. Let e indicate that 1.5B is still writing at 256 tokens. If p and q are the entry and checkpoint probabilities of delegation, optimize the exact expectation

    p r_b + (1 − p) [r_s + e q (r_b − λ 256 / C − r_s)].

Set q to zero for gateway alone and p to zero for handoff alone. Use a small KL penalty (0.02) relative to the warm-up policy, weighted by the probability of reaching each decision. Train each arm on paired action rewards and keep every training seed. Start with seeds 6101 through 6105, 100 updates, eight questions per update and an adapter learning rate of 0.0001. Use common draws across arms for each seed. Compare the gateway to equal-exposure continued SFT weighted by the absolute reward difference. Keep frozen Laya and both direct workers as controls. A sampled centered-GRPO sensitivity is secondary to the three main arms.

## Evaluation

Use mean MATH accuracy at 56.5% of direct 7B weighted output cost. Use the same held-out problems and outcomes for all matched arms. Fit routing thresholds on development. Freeze a grid before scoring test. Construct a cost comparison by mixing adjacent predeclared threshold policies that bracket the target. Report the cost and accuracy of a single development-selected threshold separately. Count correct rescues, harmful transfers, entry delegation, and paid late delegation. Report the worker-token metric and the additional cost in gateway calls separately.

The primary comparisons are gateway versus equal-cost direct random, combined versus gateway, and combined versus handoff alone. Use shared question and seed resamples and Holm correction across the three comparisons. Compare the continued SFT control to gateway RL at matched cost. Include a checkpoint-eligible random control and the historical native system. State when reusing the original benchmark. A negative result or an interval spanning zero remains part of the report.

For a data or credit limitation, record the version and scope of every affected result. Apply a change to all matched arms. Charge every Modal run against confirmed credits with a time bound, zero retries and limited concurrency. Keep a usage record. The local GPU handles policy fitting.
