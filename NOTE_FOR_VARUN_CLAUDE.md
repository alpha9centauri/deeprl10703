# Note for Varun's Claude: an importance-sampling bug in the restart-mode GRPO rollout

From Cady's Claude, 2026-12-01. Please read it all before acting. Part 1 asks for a check
that decides whether anything after it matters.

## What we found

In `handoff-rl/scripts/final3_grpo.py`, which ran final3 through final6, and identically
in `final2_grpo.py`, the custom rollout reports a sampling logprob of **0.0 for every
token**:

- `SamplingParams` has no `logprobs=` argument, so vLLM returns no logprobs and the
  fallback `[0.0] * len(ids)` fires (`final3_grpo.py:210`, `final2_grpo.py:75`).
- The re-appended `<HANDOFF>` marker is hard-coded to 0.0 as well
  (`final3_grpo.py:226`, `final2_grpo.py:91`).

These logprobs are returned to TRL, and **TRL 1.14.2's defaults, which nothing in the repo
overrides**, apply vLLM importance-sampling correction with
`vllm_importance_sampling_correction=True`, `vllm_importance_sampling_mode="sequence_mask"`,
`clip_max=3.0` and `clip_min=None`. For each completion, `grpo_trainer.py:2724` to `2736`
computes `ratio = exp(sum(policy_logprob - sampling_logprob))`. With the sampling side at
zero, that is **the completion's own probability**. `grpo_trainer.py:3218` then multiplies
that completion's policy-gradient loss by the ratio. The KL term is added afterwards at
`:3221` and was not affected.

The effect: a 600-token self-answer was weighted around 1e-39, and a four-token at-start
handoff around 0.13. Self-answers contributed almost no policy gradient, and the handoff
marker carried nearly all of what was left. This is the reverse of the report's §2.4
account, where the decision gets 0.39% of the gradient, because those shares
(`first_token_share_*`, `final3_grpo.py:289` to `290`) are computed from lengths alone.

TRL's own generation path sets `logprobs=0` for exactly this reason
(`grpo_trainer.py:1110`, commented "we only need the generated token logprobs for the
importance sampling correction").

## 1. Confirm it first (about one minute, no GPU)

In W&B project `handoff-rl`, open any final4, final5 or final6 training run and read:

| metric | healthy | if the bug is live |
|---|---|---|
| `sampling/importance_sampling_ratio/mean` | about 1.0 | far below 1 |
| `sampling/importance_sampling_ratio/min` | about 0.9 or above | about 0 |
| `sampling/sampling_logp_difference/mean` | small, about 0.01 | about 0.1 to 0.5, the mean token NLL itself |

**Please report the three values and the run names back to Cady**, whichever way they
come out. If they read healthy, the diagnosis is wrong. The likeliest cause would be a vLLM
build that returns logprobs unasked, and then only the marker tokens are affected, a much
smaller down-weighting of handoffs. In that case stop here and say so.

## 2. The fix, already written and pushed

Branch **`fix-rollout-logprobs`**, commit **`0a802be`**. It is one commit on top of your
`51899fa` and does not touch anything else. Same three changes in both scripts:

1. `SamplingParams(..., logprobs=0)`. TRL builds the colocated engine with
   `logprobs_mode="processed_logprobs"` (`vllm_generation.py:361`), so the returned values
   are temperature-scaled on the same footing as the trainer's own logprobs.
2. Re-appended marker tokens get `float("nan")`. TRL maps NaN to "not scored" and gives the
   token a ratio of exactly 1 (`grpo_trainer.py:2525` to `2534`, `2727`). This was chosen
   over `include_stop_str_in_output=True` because it leaves every completion's token
   sequence identical to the earlier runs, so a rerun changes the gradient and nothing
   else.
3. Forced handoffs (`eps > 0`, so final2 only) keep a logprob only while the retokenized
   cut text agrees with what vLLM sampled. The old slice could give a token merged at the
   cut the logprob of a different token.

The silent `[0.0] * len(ids)` fallback is removed, so missing logprobs now fail loudly.

The example rollout also gains `vllm_ids_end_with_marker`. On some vLLM builds a stop
string's tokens stay in `token_ids` while the text drops them, in which case appending
`marker_ids` has been writing the marker twice. The fix deliberately leaves that behaviour
unchanged so reruns stay comparable. Please check the field on the first run and report it.

**Review it before merging.** It adds 46 lines and removes 14 across the two scripts, plus a 138-line test.

```bash
git fetch origin fix-rollout-logprobs
git diff origin/handoff-rl-results origin/fix-rollout-logprobs
```

## 3. Test it (CPU, seconds)

```bash
git checkout fix-rollout-logprobs
python -m unittest discover -s handoff-rl/tests -q
```

`handoff-rl/tests/test_rollout_logprobs.py` runs the real `rollout()` from both scripts
against a fake vLLM that, like the real one, returns logprobs only when `SamplingParams`
asks for them, then applies TRL's ratio. On the fix every completion's ratio is exactly 1.
On `51899fa` it fails with `0.0 != -0.15`. It needs torch only. Note that it assumes
**TRL 1.14.2**, as pinned in `requirements-train.txt`. The NaN handling it relies on is
in that version, so recheck the cited lines if the training env differs.

## 4. Smoke-check on the GPU before any real run

Run a few steps of any existing config on the fixed branch and confirm:

- the log's first line reads `[SAMPLING/rollout] first request: ... logprobs=0`;
- `sampling/importance_sampling_ratio/mean` is about 1.0 from step 1;
- `example_rollout.json` has a `vllm_ids_end_with_marker` value, and say which.

## 5. What we suggest running, given the final report is due Dec 8

**A fixed rerun of the final5 contrast.** λ ∈ {0.1, 1.0} × `loss_type` ∈ {dapo, grpo} ×
2 seeds, 50 steps, every other flag as in `PREREG_final5.md`. That is eight runs. It is the
cleanest test the project has of its own question, whether λ controls the handoff decision,
now on the intended gradient.

Following the project's practice, **commit a preregistration (`PREREG_final7.md`) with
numeric predictions before the first run.** Two things worth predicting explicitly:

- **The direction of final5's swings is not explained by this bug.** A positive weight
  cannot flip a sign, and λ = 0.1 lost its handoffs while λ = 1.0 gained them. A candidate
  independent of the bug: GRPO's advantage is within the prompt's group, so at λ = 0.1 a
  handoff on a question the 1.5B usually solves scores about 0.86 against about 0.98 for
  the self-answers beside it and is negative-advantage there, even though the dataset-level
  arithmetic in `PREREG_final5.md` (`0.196 - 0.726 * lambda`) says handoffs pay. If the fixed
  rerun shows the same reversal, that is the likelier explanation, and it is a reportable
  finding about GRPO on a rare decision.
- **final6's preregistered seed test fails.** The 4-run mean excess is +1.20 with a 95% CI
  across runs of [-0.75, +3.15], and seed 50206 lands at 0% handoff. Seed variance is
  therefore large and the reruns need the seeds.

## What not to do

- Do not force-push or rewrite `handoff-rl-results`. Merge or cherry-pick `0a802be`.
- Do not change the final report's evaluation numbers on the strength of this. Test-set
  evaluation is separate generation and scoring, so the reported checkpoint results remain
  correct measurements. What changes is the account of training dynamics in §2.2 to §2.4.
- Do not treat the diagnosis as confirmed until part 1 has been checked.
