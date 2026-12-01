# Prompted self-routing baseline — pre-registration

Written and committed **before any GPU run for this experiment**. Current time at
writing: **2026-11-17 21:06 PST**. Earlier pre-registrations: `PREREG.md`,
`PREREG_week2.md`, `PREREG_week2b.md`.

## What this measures

The small model (Qwen2.5-1.5B-Instruct) is told it may hand a question off to a
stronger model. We measure **whether it hands off on the right questions** — that
is, whether its own sense of when it will fail is better than routing at random.
No training; this is a prompting baseline for the midway report.

## Question set

The team's **Week 5 TEST split only**, both datasets: **GSM8K 3,473** and
**MATH 4,500** (7,973 questions), copied to `data/splits_week5/` from
deeprl10703 at commit `d66354f`, split seed 10703.

These share **no question with Week 1**, by id or by question text: GSM8K's Week 5
splits are drawn from the GSM8K *train* pool because the canonical 1,319-question
test set was retired as too small, and the Week 5 MATH test set contains no
MATH-500 question. **Small-alone and big-alone references are therefore
regenerated on these questions**; Week 1's cannot be reused. Per the team's
`PROTOCOL.md`, test is for final numbers read once per claim and never for
selection or fitting — this baseline fits nothing, so it is a legitimate read.

## Generation settings

Week 1 settings: greedy, `max_tokens` 2048, `max_model_len` 4096,
`gpu_memory_utilization` 0.85, each model's chat template, user message = question
+ newline + `Please reason step by step, and put your final answer within
\boxed{}.`

**One deliberate difference from Week 1:** these scripts pass
`generation_config="vllm"`, so the model's shipped `generation_config.json`
(`do_sample`, temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1) can
never apply. The Week 1/Week 2 runs were verified unaffected — the offline `LLM()`
path only reads those defaults when `sampling_params is None` — but this removes
the footgun rather than relying on that. Every run prints its effective
`SamplingParams` and asserts greedy before generating. Week 1 and Week 2 scripts
are untouched.

The two variants add a **system message**, which replaces Qwen's default system
line (that is what supplying a system role does in this chat template):

- **A, decide up front:** "Before solving, decide whether you can solve this
  reliably. If yes, write SOLVE and then solve it. If not, write only HANDOFF and
  stop; a stronger model will solve it."
- **B, hand off any time:** "Solve step by step. If at any point you are not
  confident you can finish correctly, write HANDOFF and stop; a stronger model
  will continue from exactly where you stopped."

The **big model never sees a system message** in either variant — it is a plain
solver, exactly as in Week 1.

## Decision rules, fixed in advance

`HANDOFF` and `SOLVE` are matched as whole words, case-sensitive (`\bHANDOFF\b`).

- **A:** hand off iff `HANDOFF` is present and either `SOLVE` is absent or
  `HANDOFF` occurs first. Neither marker present → counted as solved, and recorded
  as the format failure `no_marker`.
- **B:** hand off iff `HANDOFF` is present; the prefix handed to the big model is
  the text before it. Recorded format failures: `did_not_stop` (more than 20
  non-space characters follow `HANDOFF`, i.e. it kept going after saying it would
  stop) and `empty_prefix` (nothing before `HANDOFF`, so the continuation is
  effectively big-alone).

## Cost

`cost = small_tokens x 1 + big_tokens x 5`. Every small token counts, including
tokens spent on a question that is then handed off.

**One asymmetry I want on record before seeing results.** A handed-off question in
variant A costs only the few tokens of the word HANDOFF, whereas the same-rate
random baseline pays the small model's *full* answer on every question before
routing (that is how the Week 2 cost rule works, and how the reference run was
generated). So variant A gets a structural cost advantage over random routing that
has nothing to do with judgement quality. I will report it rather than let it read
as a win, and will also report A's accuracy against random at **matched cost** as
well as matched rate.

## Predictions

Machine-readable in `prereg_selfroute_predictions.json`.

### References on the Week 5 test split

GSM8K test is drawn from the GSM8K train pool, which should behave like the test
pool, so I expect numbers close to Week 1. MATH test is a different and probably
easier mix than MATH-500, which was skewed to levels 4–5.

| | small alone | big alone |
|---|---|---|
| GSM8K | 74.0 | 91.0 |
| MATH | 55.0 | 76.0 |

### Variants

| Dataset | Variant | Handoff rate | Accuracy | Mean cost | % of big alone |
|---|---|---|---|---|---|
| GSM8K | A | 15% | 77.0 | 500 | 34% |
| GSM8K | B | 8% | 75.0 | 380 | 26% |
| MATH | A | 30% | 58.0 | 1370 | 44% |
| MATH | B | 15% | 54.0 | 900 | 29% |

### Self-judgement

I expect weak but real discrimination — the model knows *something* about
difficulty, mostly question length and surface complexity, but 1.5B instruct
models are badly calibrated and lean overconfident:

| Dataset | Variant | P(handoff \| small wrong) | P(handoff \| small right) |
|---|---|---|---|
| GSM8K | A | 25% | 12% |
| GSM8K | B | 14% | 6% |
| MATH | A | 40% | 22% |
| MATH | B | 20% | 11% |

### Format compliance

A: 5% of outputs with neither marker. B: 10% of handoffs malformed
(`did_not_stop` or `empty_prefix`), because "stop mid-solution" is a hard
instruction for a 1.5B model to follow.

## Success test

A variant passes on a dataset if it **beats same-rate random routing on accuracy
at equal or lower cost, with the paired bootstrap 95% CI on the accuracy
difference excluding zero**.

**Predicted outcome: FAIL on three of the four dataset-variant pairs, with
GSM8K/A the one I am least sure about.** The reasoning: random routing at rate r
lands accuracy near `(1-r)·small + r·big`, and self-routing only beats it by
concentrating handoffs on questions the small model actually gets wrong. At the
discrimination I predict above (25% vs 12%), the lift is a point or two — and with
3,473 and 4,500 questions a 1-point difference is right at the edge of
resolvable, so I expect at least one CI to straddle zero even where the point
estimate favours the variant. I expect **B to fail more clearly than A**, because
a model that has already committed to a solution path rarely abandons it, so B's
handoffs should be rarer and less well targeted.

## What would make me doubt the result

- A handoff rate near 0% or near 100%: the prompt would be driving a constant
  response rather than a judgement, and every downstream comparison is then vacuous.
- Variant accuracy above big alone: it would mean the handed-off questions are
  being scored against the wrong reference.
- A format-failure rate above ~25%, which would make the decision rule, not the
  model's judgement, the thing being measured.
