# Partners of a different kind: does selective handoff become learnable?

MATH, run 2026-12-02. Preregistered in `prereg/PREREG_PARTNERS.md` (`37361c4`), amended
before full generation (`61ea041`). Generation and sandboxed execution in
`partners/generate.py`, scoring in `partners/score.py`, analysis in `partners/analyze.py`.
Outputs: `partners_tests.json`, `partners_pairings.csv`, `partners_subjects.csv`.

## The partners

| action | test accuracy | mean cost (train) | phi with the 1.5B, test | only the partner solves, test |
|---|---|---|---|---|
| self, the 1.5B | 55.7% | 621 | | |
| 7B, chain of thought | 75.7% | 3,101 | 0.51 | 22.7% |
| **code**, the 7B writing one Python program | 57.7% | **988** | **0.35** | 17.0% |
| deepseek-math-7b-instruct | 47.1% | 2,004 | 0.52 | 8.1% |

Code programs are short (about 200 tokens), so a code handoff costs a third of a chain-of-
thought one. On test, 84% of programs ran, 15% crashed and 1% timed out. An oracle that
picks the best of all four per question reaches 84.9%.

## The gate: not met, narrowly, on the predictability criterion

| criterion, dev, λ = 0.3 | result | threshold | |
|---|---|---|---|
| full menu minus best single fixed action (never asking) | **+3.30** [+1.39, +5.21] | ≥ +2.0, lower bound > 0 | **met** |
| best new partner's rescue AUROC | 0.713 (code) | ≥ 0.72 | **missed by 0.007** |

By the preregistered rule, the gate is not met, so no multi-partner RL follows from it.
Test agrees with dev on the value criterion: the full menu gains **+3.74** [+2.56, +4.93]
over never asking.

## The similarity test: the less alike the partner, the more selection captures

Test, a question-level policy over the 1.5B and one partner:

| pairing | phi | share of the oracle's gain captured, λ = 0.3 | accuracy over a blind mix at equal cost, λ = 0.3 | gain over never asking, λ 0.1 / 0.3 / 1.0 |
|---|---|---|---|---|
| self + 7B | 0.51 | −1% | +1.6 points | +11.2 / −0.2 / 0.0 |
| self + deepseek | 0.52 | −8% | +0.5 points | −1.0 / −0.6 / 0.0 |
| **self + code** | **0.35** | **25%** | **+4.8 points** | **+5.6 / +4.3 / +2.5** |

**This supports explanation (a), similarity, over (b), general unpredictability.** The two
partners whose failures track the 1.5B's (phi about 0.5) give selection nothing beyond
what their price allows. The one partner whose failures differ (phi 0.35) lets a simple
probe on the 1.5B's view of the question capture a quarter of the hindsight gain. It beats
a blind mix at equal cost by 4.8 accuracy points, three times the 7B's edge. It is the
only handoff that pays at every price, including λ = 1.0, where no other handoff pays.

**Why it works: which partner helps depends on the kind of problem, and the question shows
the kind.** By subject, on test:

| subject | 1.5B | code | code minus 1.5B | code rescues | 7B rescues |
|---|---|---|---|---|---|
| Counting & Probability | 47.5 | 63.3 | **+15.8** | 25.2% | 29.4% |
| Number Theory | 48.5 | 60.3 | **+11.8** | 25.3% | 32.0% |
| Intermediate Algebra | 36.0 | 42.9 | +6.9 | 22.6% | 24.8% |
| Prealgebra | 71.1 | 76.7 | +5.6 | 15.3% | 17.9% |
| Precalculus | 41.0 | 40.0 | −1.0 | 14.9% | 26.3% |
| Geometry | 47.0 | 44.5 | −2.5 | 11.2% | 19.2% |
| Algebra | 76.1 | 65.0 | **−11.1** | 10.4% | 17.4% |

Code beats the 1.5B by 12 to 16 points on counting and number theory, and loses 11 on
algebra. The 7B's advantage, by contrast, is spread across every subject.

## Against the predictions

| quantity | predicted | actual | |
|---|---|---|---|
| code accuracy, test | 60% (45 to 72) | 57.7% | in range |
| deepseek accuracy, test | 42% (32 to 52) | 47.1% | in range |
| phi, code minus 7B | −0.10 (−0.25 to +0.02) | −0.16 | in range |
| phi, deepseek minus 7B | −0.05 (−0.20 to +0.05) | +0.01 | in range |
| rescue AUROC, code, test | 0.70 (0.60 to 0.80) | 0.66 | in range |
| oracle accuracy, full menu, test | 85% (80 to 90) | 84.9% | in range |
| full menu minus best fixed, dev | +1.5 (−0.5 to +4) | +3.3 | in range, higher |
| gate | not met | not met | as predicted, but on predictability, not value |
| code's highest edge over the 7B | Number Theory or Counting & Probability | none: code trails the 7B in every subject, least in Prealgebra (−10.0) and Counting & Probability (−11.0) | missed |

## Limits

- **Three pairings.** The similarity trend is descriptive, not a significance test.
- **Code differs in cost as well as kind.** The equal-cost comparison against a blind mix
  controls for that, and it is where code's edge is largest.
- **DeepSeek's test accuracy fell 14 points from dev**, far more than any other model's,
  and it was printed while scoring, before the gate was read. No choice depended on it.
- **Execution is free in the cost model.** Running a program takes CPU time this
  accounting does not charge.
