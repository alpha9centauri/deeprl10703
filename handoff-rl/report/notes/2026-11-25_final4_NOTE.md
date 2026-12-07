# final4 — clean lambda sweep with the truncation bug fixed

Written 2026-11-25 16:50 PST. Pre-registered in PREREG_final4.md (9afa430,
before training) with a dated deviation (d451352, before the lambda=0.3 run).

## Headline

**Two of three lambdas beat same-rate random on held-out MATH TEST,
Holm-corrected. But lambda itself does nothing.** A 10x change in the cost
penalty moves the handoff rate by less than the variation between two runs at
the *same* lambda, so this sweep cannot attribute any of its results to lambda.

| MATH TEST (4,500) | handoff | accuracy | cost | d vs same-rate random | 95% CI | p raw | **p Holm** | sig |
|---|---|---|---|---|---|---|---|---|
| **lambda = 0.1**, ckpt-25 | 33.6% | **64.29** | 1772 | **+2.25** | [1.20, 3.27] | 0.0001 | **0.0003** | **yes** |
| lambda = 0.3, ckpt-50 | 6.9% | 56.67 | 880 | +0.10 | [-1.07, 1.26] | 0.8632 | 0.8632 | no |
| **lambda = 1.0**, ckpt-25 | 31.6% | **63.29** | 1707 | **+1.65** | [0.58, 2.74] | 0.0032 | **0.0064** | **yes** |
| 1.5B alone | 0% | 55.13 | 619 | — | | | | |
| R-immediate | 11.8% | 58.04 | 1041 | — | | | | |
| final3 runA ckpt-100 | 29.4% | 62.67 | 1577 | — | | | | |
| 7B alone | 100% | 75.69 | 3134 | — | | | | |

## The reward is finally clean, and that is this phase's real deliverable

All three runs measured their self-answer clip rate **directly** (counting
non-handoff completions with `finish_reason == "length"`), per step:

| run | last-25-step clip | verdict (threshold 20%) |
|---|---|---|
| lambda = 0.1 | **1.4%** | clean |
| lambda = 0.3 | **1.5%** | clean |
| lambda = 1.0 | **1.3%** | clean |

No run collapsed; none tripped the guard. So for the first time the sweep rests
on a reward that is not materially corrupted by truncation.

### Correction: final3's "33.4% clip" was my error, and run D was never contaminated

The deviation above was requested on the grounds that run D clipped 33.4%. That
figure was wrong, and it was wrong in the final3 NOTE too.

| run | cap | TRL `clipped_ratio` | handoff rate | difference | old derived figure | DIRECT |
|---|---|---|---|---|---|---|
| final3 runA | 512 | 0.466 | 0.278 | +0.188 | 64.6% | — |
| final3 runD | 2048 | 0.247 | 0.233 | **+0.014** | 32.2% | — |
| **final4 lambda=0.1** | 2048 | **0.243** | **0.233** | **+0.011** | **31.7%** | **1.4%** |

**What actually differed between run D and lambda=0.1: nothing. The measurement
differed.** TRL's `completions/clipped_ratio` counts completions that do not end
in EOS, and every handoff ends with the appended `<HANDOFF>` marker rather than
EOS, so each handoff is counted as clipped. At cap 2048 `clipped_ratio` is
almost exactly the handoff rate (0.247 vs 0.233), and the ~1% residual is the
only real truncation. final3 divided that by `(1 - handoff rate)`,
double-counting handoffs and manufacturing 33% out of ~1%. Applying the same
derivation to lambda=0.1 gives 31.7% where direct measurement gives 1.4%.

Corrected: run A at cap 512 really did clip about **26%** of self-answers —
genuinely affected, by a quarter not two-thirds. Run D clipped about **1.8%**
and was **not** contaminated. The final3 NOTE's claim that "the 2048 fix is
partial" is withdrawn.

## Lambda does nothing, and here is the measurement that shows it

Training-pool handoff rate, by block, at matched steps:

| steps | lambda=0.1 | lambda=0.3 | lambda=1.0 |
|---|---|---|---|
| 0-24 | 13.9% | 19.6% | 14.4% |
| 25-49 | 21.2% | 21.5% | 21.5% |
| 50-74 | 26.1% | 20.9% | 26.3% |
| 75-99 | 23.2% | 24.1% | 26.0% |

Mean reward separates exactly as designed (+0.69 / +0.61 / +0.23 over the last
25 steps), so the penalty reaches the **reward**. It does not reach the
**decision**.

**The decisive comparison is against run-to-run noise.** The fresh lambda=0.3
and final3 run D are configuration-identical — same lr, beta, cap, steps,
checkpoint interval, temperature, seed — and they diverge:

| | best checkpoint | handoff | MATH DEV acc | excess over own random |
|---|---|---|---|---|
| final3 run D (lambda 0.3) | ckpt-25 | 29.9% | 70.80 | **+1.93** |
| final4 lambda 0.3 (fresh) | ckpt-50 | 7.2% | 65.30 | **+0.58** |

**1.35 points of spread at a single lambda.** Across a 10x lambda range the
selected checkpoints span 1.85 points (+2.42, +0.58, +2.43 on DEV). The lambda
effect is the same order as the noise, and the ordering is not monotone
(0.1 ~ 1.0 >> 0.3). This sweep cannot attribute anything to lambda.

I had planned to reuse run D as the lambda=0.3 arm, which would have reported
+1.93 and produced a tidier, monotone-looking story. That would have been an
artifact of mixing one lucky run into two fresh ones. Retraining it is the only
reason the noise floor is visible at all.

**A second correction.** I justified that reuse by saying two processes with
matched settings had produced bit-identical rollouts in final3. That evidence
was a 4-step *inference-only* probe. Once training starts, vLLM weight sync,
LoRA updates and batched sampling compound: of 100 matched steps, **1** agreed
exactly on both chosen-count and reward.

## Secondary results

| system | vs | d accuracy | 95% CI | p |
|---|---|---|---|---|
| lambda 0.1 | R-immediate, excess-over-random diff-in-diff | **+1.78** | [0.70, 2.84] | **0.0012** |
| lambda 1.0 | same | **+1.18** | [0.12, 2.24] | **0.0298** |
| lambda 0.3 | same | -0.37 | [-1.38, 0.62] | 0.4622 |
| lambda 0.1 | final3 runA ckpt-100 | **+1.62** | [0.53, 2.69] | 0.0042 (cost +195) |
| lambda 1.0 | final3 runA ckpt-100 | +0.62 | [-0.44, 1.67] | 0.2660 |
| lambda 0.3 | final3 runA ckpt-100 | -6.01 | [-7.13, -4.87] | 0.0001 (cost -698) |
| lambda 0.1 | Router 2, COST-matched (25.7%) | +0.53 | [-0.67, 1.71] | 0.3932 |
| lambda 1.0 | Router 2, COST-matched (24.0%) | +0.09 | [-1.13, 1.29] | 0.8996 |
| lambda 0.3 | Router 2, COST-matched (5.3%) | -0.72 | [-1.96, 0.51] | 0.2572 |

Two things stand out. **lambda=0.1 beats R-immediate on the spend-controlled
diff-in-diff at p = 0.0012** — stronger than final3's +1.03 (p = 0.064), so on
this evidence GRPO does add something beyond the warm-up. And **at equal cost
all three still tie Router 2**, a seven-feature logistic regression fitted on
DEV. That result has now survived two independent phases.

## Predictions vs actual

| | predicted | actual |
|---|---|---|
| chosen temperature | — (rule) | **0.9** (all three temps cleared the clip bar) |
| probe's purpose | find a temperature that fixes clipping | **clip was already 2.4% at T=0.9**; final3's 33% was a measurement error |
| lambda = 0.1, MATH DEV @100 | 40% handoff / 72.5 / 1950 | 13.9% / 65.70 / 1112 |
| lambda = 1.0, MATH DEV @100 | 5% handoff / 64.5 / 740 | 14.4% / 66.20 / 1101 |
| handoff rate monotone in lambda | predicted (rise / flat / fall) | **did not happen** |
| fresh lambda=0.3 reproduces run D | predicted close reproduction | **did not** — 1 of 100 steps matched |
| collapse guard tripped | neither run | **correct**, none tripped |
| clip rate by step 100 | 10-25% | **1.3-1.5%** |
| TEST primary | 0.3 and 0.1 pass, 1.0 fails | **0.1 and 1.0 pass, 0.3 fails** |

The directional prediction about lambda was wrong, the reproduction prediction
was wrong, and I named the wrong two of three on the primary test. The clip
prediction was wrong in the useful direction: it exposed the measurement error.

## Cost

**8h01m** GPU wall across 19 wrapper runs, GPU 0 only. Three trainings at 2.32,
2.39 and 2.30 h (83-86 s/step, peak 21.6 GiB); 12 DEV evaluations; 3 TEST reads;
1 temperature probe.

## Files

```
tables/final4_test_primary.csv    three primary comparisons, Holm-corrected
tables/final4_test_main.csv       every system on both TEST datasets
tables/final4_test_secondary.csv  diff-in-diff, vs runA, cost-matched Router 2
tables/final4_test_by_level.csv   MATH TEST levels 1-5
plots/final4_test_math.png        MATH TEST cost vs accuracy with the random line
plots/final4_curves.png           handoff rate / reward / CLIP RATE / KL, 3 lambdas
runs/main1/final4_probe.json      the temperature probe, all three rows
runs/main1/final4_dev_table.json  all 12 checkpoints with their excess
runs/main1/final4_selected.json   the three selected checkpoints
PREREG_final4.md                  predictions, the rule, and the dated deviation
```

Best checkpoint: `runs/main1/final4-lam0.1/ckpt-25` — MATH TEST 64.29% at 33.6%
handoff, +2.25 over same-rate random (Holm p = 0.0003).

## What this establishes

With a demonstrably clean reward, a GRPO handoff policy beats random routing on
a held-out set, and beats the warm-up it started from once spend is controlled.
That is the strongest positive the project has produced.

It does not establish that the cost coefficient does anything. Lambda spans a
10x range and produces differences no larger than re-running the same
configuration twice. Any future sweep over this reward needs **several seeds per
setting** before a per-setting difference means anything; with one run per
lambda, the sweep was never able to answer the question it was built to ask.

---

# Loss-aggregation check — CPU only, no training

Added 2026-11-25 17:20 PST. Secondary/exploratory. **This is the most likely
mechanical explanation for the lambda null, and it was not checked in any
earlier phase.**

## 1. Versions and the aggregation that actually ran

```
trl            1.14.2      (installed 2026-11-04, unchanged since)
transformers   5.20.2
torch          2.10.0+cu128
```

`loss_type` is **never set** in `final2_grpo.py` or `final3_grpo.py`, and no
launch command in final2, final3 or final4 passes it, so every GRPO run in all
three phases used the TRL 1.14.2 default, read from the installed
`GRPOConfig`:

| field | value |
|---|---|
| `loss_type` | **`'dapo'`** |
| `importance_sampling_level` | `'token'` |
| `scale_rewards` | `'group'` |
| `vllm_importance_sampling_correction` | `True` (mode `sequence_mask`, clip max 3.0) |

The aggregation itself, from `trl/trainer/grpo_trainer.py` (the `cispo`/`dapo`/
`vespo` branch):

```python
normalizer = inputs["num_items_in_batch"].clamp(min=1.0) / self.accelerator.num_processes
if mode == "train":
    normalizer = normalizer * self.current_gradient_accumulation_steps / self.args.steps_per_generation
loss = (per_token_loss * mask).sum() / normalizer
```

`num_items_in_batch` is the **total number of completion tokens in the
generation batch**, so `dapo` is a flat token-mean: **every token carries equal
weight, and a sequence's total weight is proportional to its length.** There is
no per-sequence length normalisation. (The `grpo` branch, for contrast, is
`((per_token_loss*mask).sum(-1) / mask.sum(-1)).mean()` — each *sequence* gets
1/G of the weight regardless of length.)

## 2. Where the policy-gradient weight actually goes

The `<HANDOFF>` marker is **4 tokens** (`[73585, 3976, 27068, 29]`), and every
handoff in these runs is at-start, so a handoff completion **is** those 4
tokens. One logged batch, final4 lambda=1.0 step 99 (64 completions, 17
handoffs, mean completion length 270.2, 17,293 total tokens):

| | share of total policy-gradient weight |
|---|---|
| first (decision) token of each sequence | **0.370%** (64 / 17,293) |
| all other tokens | **99.630%** |
| **all tokens of all handoff sequences** | **0.393%** (68 tokens) |
| all tokens of all self-answer sequences | 99.607% (17,225 tokens) |

Step 50 of the same run, as a second batch: decision tokens **0.262%**, handoff
sequences **0.262%** of 24,448 tokens.

**So the decision this project exists to learn receives about three parts in a
thousand of the gradient.** The other 99.7% shapes the wording of self-answers.

### The same batch under TRL's other aggregation

| loss_type | weight on all handoff sequences | first-token share |
|---|---|---|
| **`dapo`** (what ran) | **0.39%** | 0.370% |
| `grpo` | **26.56%** (= 17/64, their share of *sequences*) | >= 6.84% |

**A 68x difference in how much gradient the handoff decision receives**, purely
from the default `loss_type`. The `grpo` figure for handoff sequences is exact
(sequence-normalised, so it is just their count share); the first-token bound is
Jensen on the self-answer lengths, whose per-sequence distribution was not
logged — the true value is higher.

## 3. What this means for the earlier conclusions

This is a mechanism that fits every null the project has recorded. The reward
*does* differentiate handing off from self-answering — final4 measured mean
reward +0.69 / +0.61 / +0.23 across lambda — but under a token-mean loss that
signal is applied to a 4-token action competing with ~17,000 tokens of
self-answer text in the same batch. A 10x change in lambda rescales 0.39% of
the gradient.

It does **not** overturn the positive TEST results: lambda=0.1 ckpt-25 still
beats same-rate random by +2.25 (Holm p = 0.0003) and R-immediate by +1.78 on
the spend-controlled diff-in-diff. Those are measured outcomes and stand.

It does change the standing recommendation. Previously: "several seeds per
setting". Now, before more seeds, **re-run one lambda contrast with
`loss_type='grpo'`** (or an explicit decision-token weighting). If the handoff
rate responds to lambda there and not under `dapo`, the three phases of null
lambda response are explained by an aggregation default rather than by anything
about routing. That is a cheap, decisive experiment and it should come first.

**Caveat on what is measured here.** These are weight *shares* derived from
logged batch aggregates and the known 4-token marker, not instrumented
gradients. Per-sequence completion lengths were never logged
(`log_completions=False`), so the `grpo` first-token figure is a bound rather
than an exact value. The `dapo` numbers are exact, since that aggregation
depends only on token counts.
