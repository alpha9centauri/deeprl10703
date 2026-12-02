# Probe check: does the 1.5B know when it is failing?

Written 2026-12-02, before any hidden state is extracted.

## Why

E1 found that a hindsight oracle gains about 17 reward points × 100 over never asking at
λ = 0.3 on test, while the best policy that cannot see the future (S3, which reads the
logprobs of the attempt so far) gains about 1. Wave 1 then showed that GRPO collapses the
handoff to always or never. Both are capped by the same thing: nothing we have given a
policy predicts the 1.5B's failure well. Before designing any further RL, this check asks
whether that information exists inside the 1.5B at all. If it does, training the model to
act on it has real headroom. If it does not, no handoff policy can reach the oracle's gain
in this pair, and the report says so.

## Data

E1's cached greedy answers of Qwen2.5-1.5B-Instruct on the Week 5 MATH splits, with E1's
correctness labels and the 7B's cached answers. Probes are fit on train (2,500), every
choice is made on dev (1,500), and test (4,500) is used once.

## Features

The 1.5B, unchanged, reads the prompt followed by its own cached answer. Hidden states are
taken from layers 7, 14, 21 and 28 at these points in the answer:

- **t = 0**, the last prompt token: what the model knows before it starts
- **t = 64, 128, 256 and 512 tokens** into the answer, where the answer is that long
- **the end**, after the whole answer: available only to a decision made after answering

**Baseline at each point:** E1's six logprob features of the attempt so far. At t = 0, the
baseline is E1's question embedding, which is what A1 used.

## Probes and policies

L2 logistic regression predicting the 1.5B's correctness, with features standardized on
train. The inverse regularization strength and the layer are chosen on dev by AUROC, at
each point separately. The same applies to the baseline.

Each probe becomes a handoff policy in E1's restart environment. The policy hands off at
the first point where predicted correctness falls below a threshold, which is chosen on
dev for each λ. Two kinds of policy:

- **during the answer**: points t = 0 to 512, E1's accounting (cost = t + 5 × 7B tokens)
- **after the answer**: the end point only, which costs the whole answer plus 5 × 7B
  tokens. E1 did not include this option.

λ ∈ {0.1, 0.3, 1.0}; λ = 0.3 is primary.

## Primary outcomes, test, λ = 0.3

1. **Gain of the best hidden-state policy over never asking**, reward × 100. The best is
   chosen on dev between "during" and "after". Paired bootstrap over questions,
   B = 10,000, seed 20261202.
2. **Hidden-state policy minus the logprob baseline policy of the same kind**, with the
   same bootstrap.

Also reported: AUROC at every point and layer, the share of the oracle's gain captured,
and every λ.

## Decision rule, fixed now

- **Go: design RL around this signal** if outcome 1 is at least **+3.0** and outcome 2's
  interval excludes 0. The information exists, the visible signals miss it, and there is
  headroom worth training for.
- **Stop: no further handoff RL** if outcome 1 is under **+2.0**, or outcome 2's interval
  includes 0 with a point estimate under +1.0. The report then argues that the oracle's
  gain is out of reach from inside the 1.5B in this pair.
- **Anything between** is reported as weak signal. We decide with that label attached and
  no further looks at test.

## Predictions

| quantity | prediction | surprised outside |
|---|---|---|
| AUROC, best layer, end of answer | 0.82 | 0.70 to 0.92 |
| AUROC, best layer, t = 0 | 0.72 | 0.60 to 0.80 |
| AUROC, logprob baseline, end of answer | 0.75 | 0.65 to 0.85 |
| Outcome 1 | +2.5 | 0 to +6 |
| Outcome 2 | +1.0 | −1 to +3 |
| Verdict | between, weak signal | |

## Amendment 1, before the one look at test (2026-12-02)

**What prompted it.** A check run used only train and dev, with dev split in half to stand
in for dev and test (`probe/analyze.py --check`). The probes predict the 1.5B's
correctness very well: about 0.86 AUROC at t = 0 and 0.90 at the end. Yet the dev-tuned
policy at λ = 0.3 hands off on nothing. A dev-only diagnosis shows why. On the fifth of
questions the probe rates least likely to be solved, the 7B is right only about half the
time, so the advantage of handing off is about 0.38 against a cost of about 0.30. The
preregistered policy thresholds the 1.5B's predicted correctness alone, and so ignores
the partner's side of the trade.

**Unchanged:** the primary outcomes, the policies they are computed from, and the go and
stop thresholds.

**Added as secondary, reported on test beside the primary:**

- **A gain policy.** A second probe, with the same layer and strength, predicts the 7B's
  correctness from the same 1.5B states. The policy hands off where the predicted 1.5B
  correctness minus the predicted 7B correctness falls below a threshold, chosen on dev
  per λ, during or after the answer.
- **The diagnosis.** By fifth of the predicted 1.5B correctness, at t = 0 and at the end:
  observed 1.5B accuracy, 7B accuracy and the rescuable share (1.5B wrong, 7B right).
  Plus AUROC for the 7B's correctness and for rescuability.

The verdict still comes from the primary outcomes alone.

## Amendment 2, the partner's side (2026-12-02)

Written after the probe check's test result (verdict: stop), before any 7B hidden state is
extracted.

**Question.** The 1.5B's states rank its own failures well, but they rank rescuability (1.5B
wrong, 7B right) only at 0.65 to 0.72 AUROC, and no policy built on them gains. Does the
7B's own read of the question tell rescuable failures apart from the ones both models fail?

**Features.** The 7B, unchanged, reads the prompt only: layers 7, 14, 21 and 28 at the last
prompt token. Probes as before: fit on train, layer and strength chosen on dev by AUROC for
the 7B's correctness, test once.

**Cost of consulting.** The 7B's prefill on the prompt is charged as if generated: 5 × its
prompt tokens, about 113 on test, so about 0.055 reward at λ = 0.3. This is conservative,
since prefill is far cheaper than decoding in practice. A consult that ends in a handoff is
not charged the prompt again, since generation continues from the prefill.

**Primary policy, a cascade after the answer.** The 1.5B answers. Where its end-of-answer
probe (from the check) puts its correctness below τ1, the 7B is consulted. Where the 1.5B's
predicted correctness minus the 7B probe's predicted correctness then falls below τ2, the
question is handed off. τ1 and τ2 are chosen on dev per λ, from a grid.

**Primary outcomes, test, λ = 0.3,** paired bootstrap as before:

- **P1.** Cascade minus never asking, reward × 100.
- **P2.** Cascade minus the 1.5B-only gain policy (`gain`, after the answer, from the check).

**Secondary.** Test AUROC of the 7B's question state for its own correctness and for
rescuability, beside the 1.5B's (0.843 and 0.645 at t = 0). The same cascade with free
consultation, as an upper bound on what the information is worth. Every λ.

**Decision rule.**

- **Partner information unlocks the gain** if P1 is at least **+3.0** and P2's interval
  excludes 0. Then a two-model decision has real headroom, and that is where RL belongs.
- **The gain is out of reach** if P1 is under **+2.0**, or P2's interval includes 0. Neither
  model's read of the question, nor the small model's attempt, separates the rescuable
  questions, and the report concludes that.
- **Between:** weak, reported as such.

**Predictions.**

| quantity | prediction | surprised outside |
|---|---|---|
| AUROC, 7B state, 7B correct | 0.86 | 0.78 to 0.92 |
| AUROC, 7B state, rescuable | 0.68 | 0.58 to 0.78 |
| P1 | +1.0 | −1 to +4 |
| P2 | +0.5 | −1 to +3 |
| Free-consultation cascade minus never | +2.0 | 0 to +6 |
| Verdict | out of reach | |
