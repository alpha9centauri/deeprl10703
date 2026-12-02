# Partners of a different kind: does selective handoff become learnable?

Written 2026-12-02, before any partner output is generated.

## Question

Selective handoff from the 1.5B to the Qwen 7B fails. The two models rank questions by
difficulty almost identically (Spearman 0.91), and the questions the 7B rescues are
predictable only at 0.65 AUROC from either model. Connor's 3B-to-7B gateway fails the same
way. Every pair so far comes from one family, so two explanations remain open:

- **(a) Similarity.** The partners fail on the same questions. A partner with different
  strengths would make the choice predictable.
- **(b) Unpredictability.** Whether a model solves a given problem is close to
  unpredictable, whoever the partner is.

This check varies how alike the partners are and asks whether learnability follows. It is
also the gate for any further RL: a multi-partner GRPO experiment runs only if the menu
has learnable value.

## Partners

All greedy, 2,048 max tokens, vLLM 0.21.0 with `generation_config="vllm"`, on every
question of the Week 5 MATH train (2,500), dev (1,500) and test (4,500):

| action | model and method | cost per generated token |
|---|---|---|
| self | Qwen2.5-1.5B-Instruct, chain of thought (E1's cache) | 1 |
| 7B | Qwen2.5-7B-Instruct, chain of thought (E1's cache) | 5 |
| code | Qwen2.5-7B-Instruct writes one Python program, which runs once | 5 |
| deepseek | deepseek-math-7b-instruct, chain of thought, E1's instruction | 5 |

**code** gets its own prompt asking for one Python program that prints only the final
answer, using exact arithmetic or sympy. The program runs once with a 10-second limit, in
a Modal container with no network access. The last printed line is scored with
math-verify, as `\boxed{line}` or as the bare line, and counts as correct if either form
verifies. A program that fails, times out or prints nothing is wrong. Execution is not
charged.

## Measures, for each pairing of self with one partner and for the full menu

- **Complementarity:** the share solved only by the partner, and the correlation between
  the two models' correctness (phi).
- **Predictability:** test AUROC, from the 1.5B's question state, for the partner's
  correctness and for rescue (self wrong, partner right). Probes as in the probe check:
  layer 21, the last prompt token, L2 logistic, strength chosen on dev.
- **Captured gain at λ = 0.3:** a question-level policy picks the action with the highest
  p̂ − λ · c̄ / 3,101. Here p̂ is the probe's predicted correctness for that action, and c̄
  is the action's mean cost on train. Reported against never asking, against the best
  single fixed action, against a blind mix at equal cost, and as a share of the hindsight
  oracle's gain over never asking.
- **By subject:** each action's accuracy and rescue share per MATH subject.

## Gate, decided on dev

**Go to multi-partner RL** only if both hold:

- the full-menu policy beats the best single fixed action on dev at λ = 0.3 by at least
  **+2.0** reward × 100, with the paired bootstrap's lower bound above 0;
- at least one new partner's rescue is predictable on dev at **AUROC 0.72 or higher**,
  against 0.65 for the 7B.

Otherwise, no further RL. Test is then used once, for the descriptive measures above.

## The test of (a) against (b), on test

The figure plots captured share of the oracle's gain against phi, one point per pairing.
**(a) predicts** the share rises as phi falls. **(b) predicts** it stays near zero for every
pairing. With three pairings this is descriptive, not a significance test.

## Predictions

| quantity | prediction | surprised outside |
|---|---|---|
| code accuracy, test | 60% | 45 to 72 |
| deepseek accuracy, test | 42% | 32 to 52 |
| phi with self: code minus 7B | −0.10 | −0.25 to +0.02 |
| phi with self: deepseek minus 7B | −0.05 | −0.20 to +0.05 |
| rescue AUROC, code, test | 0.70 | 0.60 to 0.80 |
| oracle accuracy over the full menu, test | 85% | 80 to 90 |
| full menu minus best single fixed action, dev, λ = 0.3 | +1.5 | −0.5 to +4 |
| gate | not met | |
| code's accuracy edge over 7B, highest subject | Number Theory or Counting & Probability | |

## Amendment 1, before full generation (2026-12-02)

Prompted by a 16-question dev smoke test, the only partner output seen so far.

- **Code scoring.** Drop the bare-line form. math-verify extracts the first number from a
  line like `12/a`, which scored it correct against a gold answer of 12. Add a sympy form:
  inside the sandbox, the last printed line is parsed by `sympy.sympify` and rendered with
  `sympy.latex`, with a 5-second limit, so that a Python-syntax answer like
  `18*x**3 + 8*x**2` is checked as `18 x^{3} + 8 x^{2}`. A code answer is correct if
  `\boxed{line}` or `\boxed{sympy form}` verifies. The sympy step runs in the sandbox
  because `sympify` evaluates its input.
- **DeepSeek tokenization.** transformers 5.8.1 loads deepseek-math-7b-instruct's tokenizer
  with the wrong pre-tokenizer, which drops every space from the prompt. Prompts are
  therefore encoded, and answers decoded, with the model's own `tokenizer.json` through
  the `tokenizers` library, using the model's chat template verbatim. Generation stops at
  its end-of-sentence token.
