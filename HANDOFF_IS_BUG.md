# The restart-mode GRPO runs trained on a different gradient than the report describes

Found 2026-12-01 reading `origin/handoff-rl-results` (`51899fa`) against the TRL 1.14.2
source. It affects every restart-mode GRPO phase, final2 through final6. **The evaluation
numbers are still valid measurements of the checkpoints. What changes is the account of
why training did what it did**, which is most of §2.2 to §2.4 of the draft.

Confirming it takes one minute in W&B (part 3), so do that before acting on anything
below.

## 1. What the code does

In `handoff-rl/scripts/final3_grpo.py`, which every phase from final3 to final6 runs (it is
the only script with `--loss-type`), and identically in `final2_grpo.py` (lines 75 and 91):

```python
sp = SamplingParams(n=1, temperature=..., top_p=1.0, max_tokens=...,
                    stop=[MARKER], include_stop_str_in_output=False)   # no logprobs=
...
lps = ([l[t].logprob for l, t in zip(c.logprobs, ids)]
       if c.logprobs else [0.0] * len(ids))                            # line 210
...
if did:
    ids = ids + marker_ids
    lps = lps + [0.0] * len(marker_ids)                                # line 226
...
return {..., "logprobs": logprobs, ...}                                # line 323
```

Two problems, the second containing the first:

- **vLLM is never asked for logprobs.** `SamplingParams` has no `logprobs=` argument, so
  `c.logprobs` comes back empty and the fallback fires: **every token of every completion
  is reported with sampling logprob 0.0**, meaning probability 1. TRL's own generation path
  sets `logprobs=0` precisely to avoid this (`grpo_trainer.py:1110`, commented "we only
  need the generated token logprobs for the importance sampling correction").
- Even if they were requested, the re-appended `<HANDOFF>` marker tokens are hard-coded
  to 0.0.

## 2. What TRL 1.14.2 does with those numbers

Nothing in the repository overrides the importance-sampling settings
(`git grep importance_sampling` returns nothing), so the defaults apply:

| setting | default | source |
|---|---|---|
| `vllm_importance_sampling_correction` | `True` | `grpo_config.py:920` |
| `vllm_importance_sampling_mode` | `"sequence_mask"` | `grpo_config.py:929` |
| `vllm_importance_sampling_clip_max` | `3.0` | `grpo_config.py:942` |
| `vllm_importance_sampling_clip_min` | `None` (no lower bound) | `grpo_config.py:950` |

In `sequence_mask` mode the trainer computes one ratio per completion
(`grpo_trainer.py:2724` to `2736`):

```
ratio = exp( sum over tokens of (policy logprob - sampling logprob) )
      = exp( sum over tokens of policy logprob )        # sampling logprob is 0.0
      = P(this completion under the current policy)
```

It masks only ratios above 3.0, and these are all at most 1, so none are masked. Then
`grpo_trainer.py:3218` multiplies each completion's policy-gradient loss by its ratio.
The KL term is added afterwards at `:3221`, unscaled, so the KL anchor was intact.

**So each completion's policy gradient was weighted by that completion's own probability.**
Illustrative magnitudes, not measured:

| completion | log-probability | weight |
|---|---|---|
| 600-token self-answer, mean token NLL 0.15 | about -90 | about 1e-39 |
| 100-token self-answer, mean token NLL 0.10 | about -10 | about 5e-5 |
| 4-token at-start handoff, P(handoff) about 0.13 | about -2 | about 0.13 |

Self-answers contributed essentially no policy gradient. What survived came almost entirely
from short completions, and above all from the handoff marker.

## 3. How to confirm it in a minute

TRL logs both quantities every step (`grpo_trainer.py:2927` to `2960`). In the W&B project
`handoff-rl`, open any final4, final5 or final6 run and look at:

| metric | healthy run | if this bug is live |
|---|---|---|
| `sampling/importance_sampling_ratio/mean` | about 1.0 | far below 1, roughly the handoff share times P(handoff) |
| `sampling/importance_sampling_ratio/min` | about 0.9 or above | about 0 |
| `sampling/sampling_logp_difference/mean` | about 0.001 to 0.01 | about 0.1 to 0.5, the mean token NLL itself |

If those three read healthy, this document is wrong and can be ignored. The likeliest way
that happens is a vLLM build that returns logprobs unasked, in which case only the marker
tokens are mis-set and the effect is a much smaller down-weighting of handoffs.

## 4. What it changes in the draft

**§2.4's mechanism is built on token counts that ignore this weight.** The 0.37%, 0.39% and
26.6% figures come from `first_token_share_*` at `final3_grpo.py:289` to `290`, which are
computed from completion lengths alone. Under the weights actually applied, the handoff
completions were not starved of gradient. They carried most of the policy gradient that
existed at all. "The cost penalty reaches the reward but not the decision" may describe the
opposite of what the optimizer saw.

Several observations fit this account at least as well as the draft's:

- **Under the token-mean (`dapo`) loss**, the denominator is every token in the batch, tens
  of thousands, while the numerator is nearly all handoff tokens with weights around 0.1.
  The total policy gradient is tiny, which fits "KL to the start stayed near 6e-4" at
  lr 2e-5.
- **Under the per-sequence (`grpo`) loss**, each handoff's four tokens are divided by four,
  so the decision suddenly gets nearly the whole surviving gradient. That fits final5's
  swing to an extreme within four steps.
- **β = 0 collapsing to near-empty outputs** is consistent with a policy gradient that is
  exponentially biased toward short completions and has no KL anchor left to resist it.

What this does **not** explain is the direction of final5's swings, with λ = 0.1 dropping
handoffs and λ = 1.0 raising them. A positive weight cannot flip a sign. One candidate worth
checking is that the GRPO advantage is computed within a prompt's group, not over the
dataset: at λ = 0.1 a handoff on a question the 1.5B usually solves scores 0.86 against
0.98 for the self-answers in its group, and is negative-advantage there even though the
draft's dataset-average arithmetic says handoffs pay. That would move against the
draft's prediction without any bug at all.

**The evaluation numbers stand.** The test-set results are separate generation and scoring,
so +2.25 is a correct measurement of that checkpoint. Together with final6, though, where the
preregistered across-seed test fails (4-run mean +1.20, 95% CI [-0.75, +3.15]) and one seed
lands at 0% handoff, the RL section's two main claims are both weakened. The headline does
not replicate, and the mechanism offered for λ-insensitivity rests on a gradient that is not
the one that ran.

## 5. The fix, done

Branch `fix-rollout-logprobs`, commit `0a802be`, one commit on top of Varun's `51899fa`.
Not pushed. Both scripts get the same three changes:

1. `SamplingParams(..., logprobs=0)`, so vLLM returns each sampled token's own logprob.
   TRL builds the colocated engine with `logprobs_mode="processed_logprobs"`
   (`vllm_generation.py:361`), so these arrive temperature-scaled, on the same footing as
   the trainer's own logprobs.
2. The re-appended marker tokens get `NaN` instead of 0.0. TRL treats NaN as "not scored"
   and gives the token a ratio of exactly 1 (`grpo_trainer.py:2525` to `2534`, `2727`).
   This keeps every completion's token sequence identical to the earlier runs, so a rerun
   changes the gradient and nothing else. Switching to `include_stop_str_in_output=True`
   would also work, but it changes the token sequences and muddies the comparison.
3. Forced handoffs keep a logprob only while the retokenized cut text agrees with what vLLM
   sampled. The old slice could give a token merged at the cut the logprob of a different
   token. That was harmless while every value was a fabricated 0.0, and it would not have
   been once real values flowed.

The silent `[0.0] * len(ids)` fallback is gone, so if logprobs ever go missing again the
rollout fails loudly instead of training on a fabricated gradient.

**Tested.** `handoff-rl/tests/test_rollout_logprobs.py` runs the real `rollout()` from both
scripts against a fake vLLM that, like the real one, returns logprobs only when asked, and
applies TRL's ratio. Before and after, on the same fake:

| completion | before | after |
|---|---|---|
| 600-token self-answer | 8.2e-40 | 1 |
| 12-token self-answer | 0.301 | 1 |
| at-start handoff | 0.126 | 1 |
| mid-solution handoff | 0.021 | 1 |

The test passes on the fix and fails on `51899fa` with `0.0 != -0.15`, the fabricated value
in place of vLLM's real one.

**One thing it cannot settle offline.** On some vLLM builds a stop string's tokens stay in
`token_ids` even when they are excluded from the text, in which case appending `marker_ids`
writes the marker twice. The fix does not change that behaviour either way, so reruns stay
comparable, but the example rollout now records `vllm_ids_end_with_marker`. Check it on the
first real run.

## 6. What I would run, given five days

**A fixed rerun of final5, the cleanest experiment available.** Same two λ, same two loss
types, one bug fixed, two seeds each: eight 50-step runs. It answers the question the
project set out to ask, whether the cost weight controls the decision, on a gradient that is
finally the intended one. If λ separates the handoff rate now, that is the positive result
the paper wanted. If it still does not, the explanation is the within-group advantage
above, which is a real and reportable finding about GRPO on a rare decision.

The question-only probe from `HANDOFF_EXTENSIONS.md` is still worth running alongside. It
needs no GPU and gives a seed-free baseline for whatever the fixed runs produce.
