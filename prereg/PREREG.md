# handoff-rl, Week 1 pre-registration

Written and committed **before any GPU run**. Current time at writing:
**2026-11-04 08:22 PST**. Nothing below is revised after seeing results; actual
numbers go in the report and in `tables/predictions_vs_actual.csv` beside these.

## Question

Can Qwen2.5-1.5B-Instruct start a math solution and hand it off to
Qwen2.5-7B-Instruct to finish, saving compute without losing accuracy? Week 1
measures only. No training.

## What is measured

For every question, in every run:

- **accuracy** - math-verify agreement between the model's final answer and the
  gold answer. For GSM8K the gold answer is the number after `####`; for MATH-500
  it is the `answer` field. What is scored is the complete answer text: the model's
  own output for a baseline run, and prefix + continuation for a handoff run.
- **generated tokens per question** - `len(output.token_ids)` from vLLM, counted
  separately for the small model and the big model. For handoff rows this splits
  into `small_tokens_before_cut` and `big_tokens`.
- **finish reason** - so truncation at the 2048-token cap is visible rather than
  silently scored as a wrong answer.

Runs: 4 baselines (each model alone on each dataset) and 6 handoff runs
(3 cuts x 2 datasets). Datasets: GSM8K test (1319 questions) and MATH-500
(500 questions, `level` 1-5 kept).

## Fixed generation settings

vLLM, greedy (temperature 0), `max_tokens` 2048, `max_model_len` 4096,
`gpu_memory_utilization` 0.85, each model's own chat template. The user message is
the question, a newline, then exactly:
`Please reason step by step, and put your final answer within \boxed{}.`
Handoff continuations are assistant prefixes: the chat prompt is built with
`add_generation_prompt=True` and the cut text is appended directly, so the big
model continues the final message and does not start a new turn.

Cut rule: cut at 25 / 50 / 75% of the small model's generated tokens, then move the
cut **back to the nearest earlier line break**. If there is no earlier line break,
move back to the **nearest earlier whitespace** instead, so the prefix stays a whole
number of words and does not collapse to nothing on short single-line answers. The
rule used per question is recorded (`cut_rule`) and the counts are reported.

## Success criteria

**Reference check (step 6).** Each model's accuracy must be within **3 points** of
the published number for that model and benchmark. Source: the official Qwen2.5-LLM
blog post, <https://qwenlm.github.io/blog/qwen2.5-llm/> (the same tables appear in
the Qwen2.5 Technical Report, arXiv:2412.15115).

| Model | GSM8K | MATH |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 73.2 | 55.2 |
| Qwen2.5-7B-Instruct | 91.6 | 75.5 |

MATH-500 is a 500-problem subset of MATH, so a small difference against the MATH
column is expected and is not by itself a failure. If any model is more than 3
points off, the run stops and is reported rather than continued.

**Handoff test (step 7).** Counts as success only if **both** hold, on a dataset,
at the 50% cut:

1. accuracy is within **2 points** of the big model alone, and
2. the big model generates at least **20% fewer** tokens than it does alone.

## Predicted numbers

These are my predictions, recorded before seeing any output. Machine-readable
copies are in `prereg_predictions.json`.

### (a) Baselines

| Model | Dataset | Predicted accuracy | Predicted mean generated tokens |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct | GSM8K | 71.0 | 250 |
| Qwen2.5-1.5B-Instruct | MATH-500 | 53.0 | 560 |
| Qwen2.5-7B-Instruct | GSM8K | 91.0 | 230 |
| Qwen2.5-7B-Instruct | MATH-500 | 74.0 | 580 |

Slightly below the published numbers in each case: those were produced with Qwen's
own harness and prompt, and a single greedy pass with this fixed `\boxed{}` prompt
and a 2048-token cap should lose a little, mostly to answer-extraction and to
truncation on the hardest MATH-500 items.

### (b) Handoff accuracy

| Dataset | 25% cut | 50% cut | 75% cut |
|---|---|---|---|
| GSM8K | 90.0 | 88.5 | 84.0 |
| MATH-500 | 72.0 | 69.0 | 63.0 |

Monotone decreasing in cut length: a longer prefix commits the big model to more of
the small model's reasoning, including its mistakes. I expect the big model to
recover from a short prefix but to follow a long wrong one to a wrong answer.

Split by whether the small model's full answer was right, at the 50% cut, I predict
the gap is large - roughly 94 vs 70 on GSM8K and 85 vs 50 on MATH-500 - because the
prefix of a correct solution is usually a correct partial solution.

### (c) Predicted outcome of the handoff test

I predict the handoff test **fails** at the 50% cut on both datasets: the token
saving criterion passes comfortably (I expect the big model to generate roughly
45-55% fewer tokens, since it inherits half the work) but the accuracy criterion
fails - GSM8K narrowly (predicted 88.5 vs 91.0 alone, a 2.5-point drop against a
2-point budget) and MATH-500 clearly (predicted 69.0 vs 74.0, a 5-point drop).

### (d) Best-case ceiling

Note that ceiling **accuracy does not depend on `c_b`**: it is the fraction of
questions some option gets right, and `c_b` only reorders the options by price. So
one accuracy prediction per dataset, and one cost prediction per `c_b`.

| Dataset | Predicted ceiling accuracy | `c_b`=3 cost | `c_b`=5 cost | `c_b`=10 cost |
|---|---|---|---|---|
| GSM8K | 95.5 | 330 | 430 | 620 |
| MATH-500 | 82.0 | 1000 | 1500 | 2600 |

The ceiling should sit well above big-alone accuracy, because each option fails on
a somewhat different set of questions, and well below big-alone cost, because the
many easy questions get charged at small-model prices. This is an oracle number and
not reachable by any real router; it is the upper bound a router would be measured
against.

## What would make me doubt the result

- A truncation rate above a few percent at the 2048-token cap, which would mean the
  cap, not the model, is setting MATH-500 accuracy.
- A large `empty_no_boundary` or `empty_no_tokens` count in the cut rules, which
  would mean some handoff rows are really big-alone rows in disguise.
- A handoff accuracy that is *higher* than big-alone, which would suggest the prefix
  is acting as a prompt-format hint rather than as inherited reasoning.
