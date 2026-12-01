# MATH gateway results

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
