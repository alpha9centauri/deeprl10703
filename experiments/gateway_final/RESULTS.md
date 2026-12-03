# MATH gateway results

The cross-project analysis compares these results with earlier routing, prefix-transfer and learned-stopping experiments. It reports the gains within each routing group and a paired comparison on 92 shared questions. [Research note (PDF)](comparison/paper.pdf) · [Figures, estimates and data](comparison/README.md)

## Held-out result

**The frozen gateway missed the two-point accuracy target.** Across five fresh launches on the same 1,400 MATH test questions, gateway minus direct 7B accuracy was −4.60 percentage points (95% interval −6.03 to −3.06). The gateway used 69.60% of direct 7B’s weighted output cost (95% interval 67.60 to 71.52%). The paired mean difference between gateway cost and 80% of 7B cost was −324.1 weighted units (95% interval −389.4 to −263.6). [Paired results](artifacts/freeze-v1/final-results.json) · [Confirmation figure](artifacts/freeze-v1/confirmation.pdf)

| Held-out policy | Accuracy (95% interval, %) | Mean weighted units (95% interval) |
| --- | ---: | ---: |
| Question-only gateway | 71.30% (69.26 to 73.30) | 2,169.3 (2,098.1 to 2,243.3) |
| Direct 7B | 75.90% (73.96 to 77.76) | 3,116.8 (3,053.6 to 3,187.1) |
| Direct 3B | 66.74% (64.59 to 68.80) | 1,256.9 (1,226.0 to 1,289.8) |

At the gateway’s cost, its accuracy minus the blind direct-model mixture was +0.06 points (paired 95% interval −1.14 to +1.43). The mixture interpolates between the fixed 3B and 7B completions on the same questions.

The 95% intervals resample whole launch blocks and shared questions within subject and level, preserving the pairing between methods. Leaving out one launch at a time gave accuracy gaps of −4.95 to −4.43 points and cost ratios of 69.54 to 69.71%. [Per-block results and sensitivity](artifacts/freeze-v1/final-results.json)

| Block | Gateway accuracy | Direct 7B accuracy | Gap (points) | Gateway cost / 7B | A10 GPU-s | L40S GPU-s | Modal resource cost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 71.50% | 76.57% | −5.07 | 69.70% | 2,741 | 2,988 | $2.709 |
| 1 | 71.43% | 76.14% | −4.71 | 69.17% | 2,614 | 2,928 | $2.629 |
| 2 | 70.50% | 75.79% | −5.29 | 69.84% | 2,690 | 2,918 | $2.650 |
| 3 | 72.07% | 75.29% | −3.21 | 69.64% | 2,696 | 2,921 | $2.653 |
| 4 | 71.00% | 75.71% | −4.71 | 69.66% | 2,884 | 2,964 | $2.745 |

## Does the checkpoint help?

The frozen checkpoint finalist switched to 7B after every eligible prefix. The paired attribution audit covered 300 shared questions in each of five launches. Each contrast interpolates to that finalist’s weighted cost inside the frozen control endpoints.

| Checkpoint accuracy minus matched control | Gap (points) | Paired 95% interval (points) | Bootstrap draws outside bracket |
| --- | ---: | ---: | ---: |
| Question-only gateway | Outside bracket | Unavailable | 1,679 |
| Checkpoint with prefix features masked | 0.00 | 0.00 to 0.00 | 0 |
| Random checkpoint switch | 0.00 | 0.00 to 0.00 | 0 |
| Blind direct-model mixture | +0.01 | −2.90 to +2.83 | 0 |

Across 1,500 audit question–launch observations, 82 finished early and 1,418 were eligible. Of 1,418 switches, 117 rescued an incorrect stay and 39 harmed a correct stay. Both branches were correct on 845 and both were wrong on 417. Missed rescues among eligible stays numbered 0. The masked finalist made the same decisions, and the random-switch comparison reaches the identical all-switch endpoint. Those comparisons supply no evidence of a gain from prefix features or selective targeting. [Audit contrasts and counts](artifacts/freeze-v1/final-results.json)

The checkpoint finalist’s cost fell outside the frozen question-only bracket on the test audit. That comparison cannot establish an equal-cost advantage for either system.

The selected question-only gateway sent 676 of the 1,400 held-out questions to 7B in every launch. A separate pass through the raw records reproduced all 21,000 gateway and fixed-reference scores and weighted costs and verified the per-call output and context limits of all 25,656 recorded completions. [Raw held-out records](artifacts/freeze-v1/test-runs/)

## Serving and billing

For the matched 32-question workload, mean warm generation time per launch was 56.9 seconds for the gateway and 44.6 seconds for direct 7B. These are sums of timed generation calls, excluding cold starts. Across the five launches each timed arm processed 19,235 input tokens. The checkpoint audit also recorded 526,239 input tokens for 3B stays and 526,234 for 7B switches when the workers processed the prompts and prefixes again. Live replay reproduced 160/160 routing decisions and 60/160 full texts. Correctness differed on 14/160, and the live-minus-replayed weighted cost averaged +4.8 units per question. [Matched timing and replay](artifacts/freeze-v1/final-results.json)

Observed confirmation model loads took 124–171 seconds on A10 (6 cold starts), 134–144 seconds on L40S (5 cold starts). The per-launch GPU-seconds above are derived from Modal’s per-resource charges and GPU rates. Each launch includes the direct references, gateway, control audit and timing audit. Modal attributes billing to the whole launch.

Modal reported **$16.87 in project resource usage and $0.00 billed to the workspace** across the November and December billing cycles. Credits and included allowances covered the charges. The project total includes development, all five confirmation launches, setup, probes with posted usage and the model-cache volume. It includes 17,217 billed A10 GPU-seconds and 18,478 billed L40S GPU-seconds. The cap was $50. The final check at 2026-12-01 06:53 UTC found all 14 project apps stopped with zero running containers. [Billing receipt](artifacts/billing/final.json) · [App states](artifacts/billing/app-states-final.json)

## Development selection

On 600 development questions, the question-only gateway scored 78.33% at 70.67% of direct 7B’s weighted cost. Direct 7B scored 80.00%. This was the cheapest candidate meeting both development thresholds. It sent 303 of 600 questions to 7B. The descriptive paired gap was −1.67 accuracy points (95% interval −3.17 to 0.00). Selection used these same questions. [Frozen policy](artifacts/freeze-v1/freeze.json) · [Poster figure](artifacts/freeze-v1/development-frontier.pdf)

| Development policy | Accuracy | Mean weighted output units | Cost / direct 7B |
| --- | ---: | ---: | ---: |
| Direct 3B | 73.33% | 1,231.7 | 40.19% |
| Direct 7B | 80.00% | 3,064.5 | 100.00% |
| Frozen question-only policy (λ = 0.12589) | 78.33% | 2,165.6 | 70.67% |
| Checkpoint finalist, switch on every eligible question | 77.33% | 2,276.6 | 74.29% |
| Question only (λ = 0.3) | 75.50% | 1,622.7 | 52.95% |
| Checkpoint (λ = 0.3) | 73.83% | 1,477.7 | 48.22% |
| Checkpoint with prefix features masked (λ = 0.3) | 73.83% | 1,492.2 | 48.69% |

The checkpoint finalist routed every eligible prefix to 7B. Masking the prefix features produced the same finalist. The question-only policy at the TA’s fixed λ = 0.3 used 52.95% of direct 7B’s weighted cost and scored 2.83 points below the selected policy. At the frozen policy’s development cost, a blind mixture of the two direct workers scored 76.73% in expectation. [Development operating points](artifacts/freeze-v1/dev-grid.json)

## Held-out design

The preregistered design uses 1,400 shared questions from the 4,500-question MATH test pool excluding MATH-500. Five fresh Modal launches independently shuffle batches of 50. They include a 300-question paired control audit and 32 matched timing and replay questions per launch. Training used 1,000 unique questions with separate development data. The design and analysis were committed before the first test generation. [Locked design](artifacts/freeze-v1/test-design.json) · [Preregistration commit](https://github.com/alpha9centauri/deeprl10703/commit/f714c6f)

The five launches had a projected total resource cost of $27.81. The development disagreement between gateway and 7B was 4.67%. At a true one-point accuracy deficit and the observed development cost ratio, the design simulation estimated joint power of 6.5%, ranging from 41.9% with zero launch variation to 4.2% with twice the pilot-estimated launch standard deviation. The run-variation estimate uses two launches on the same 100 training questions. The held-out procedure runs the gateway and references live in separate batches, so its disagreement can differ from development replay. [Design pricing](artifacts/freeze-v1/affordable-design.json) · [Precision scenarios](artifacts/freeze-v1/precision.json)

## Development screen and serving checks

The 300-question screen gave direct 3B 73.0% accuracy and direct 7B 81.0%. Always staying after the 3B prefix scored 74.3% at 40.4% of direct 7B’s weighted cost. Sending every eligible prefix to 7B scored 78.0% at 74.6% of that cost. Among the 280 questions reaching 256 tokens, switching rescued 18 answers and harmed 7. Both branches were right on 197 and both were wrong on 58.

Under the 80% cost cap, an oracle choosing between the recorded outcomes could reach 80.3%. Its paired gap to direct 7B was −0.67 percentage points (95% interval −4.00 to +2.33). All 2,000 stratified bootstrap draws were feasible. The upper bound cleared the −2-point screening threshold, so both candidate families advanced. [Development screen](artifacts/dev-screen.json)

On the 96 eligible questions in the prespecified 100-question restart audit, continuation alone was correct on 5 and restart alone was correct on 8. Continuation minus restart was −3.13 accuracy points (95% interval −9.38 to +3.13) and −1,338 weighted units per question (95% interval −1,554 to −1,096). Both arms paid for the same prefix and received up to 1,792 further tokens. Only 31 of 96 truncated direct 7B outputs matched the live restart token sequence, so the comparison used live restart outputs throughout. [Restart audit](artifacts/runs/dev-b00/0000-0100/audit.json)

Two independent launches on the same 100 training questions gave direct 7B accuracies of 77% and 79% and switch accuracies of 77% and 82%. The direct 7B correctness label changed on 4 questions and the switch label changed on 7. Across the 300 development screen questions, direct 3B and a segmented 3B stay produced identical token sequences on 104 and differed in correctness on 22. The experiment therefore keeps separate direct, stay and switch outputs. The repeat contributes to the launch-variation estimate only. [Pilot replication](artifacts/pilot-repeat.json)

## Protocol

Each run used frozen Qwen2.5-Instruct 3B on A10 and 7B on L40S, greedy BF16 decoding, a 4,096-token context, and a 2,048-token total output allowance. Weighted output cost counts 2 units per emitted 3B token and 5 per emitted 7B token, including every prefix. Modal resource charges and warm generation time are separate measurements. The results apply to this 3B/7B roster and the registered MATH splits. [Experiment plan](plan.pdf) · [Pinned setup](protocol.py)
