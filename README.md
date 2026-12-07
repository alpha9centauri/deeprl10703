# handoff-rl — small-to-big model handoff on maths problems

Can a small model start a maths solution and hand it off to a bigger model to
finish, saving compute without losing accuracy?

The gateway studies train Laya to route at entry, hand off after 256 tokens, or combine both decisions. The original policies scored close to equal-cost random routing on 4,500 MATH questions. On 3,494 separate MATH questions, a gateway initialized from the small worker's prompt representation gained 2.16 accuracy points over random. The supervised worker probe alone gained 2.43 points. [MATH results and figures](experiments/gateway_handoff/RESULTS.md) · [Poster figure](experiments/gateway_handoff/results/poster-summary.pdf)

The worker-state study adds paired outputs for 5,000 diverse RL training questions. On 2,400 new Numina questions, the enriched RL gateway scored 47.82%, handoff alone 47.93%, and the combined policy 48.27%. Random routing scored 46.06% and the supervised combined initializer 48.38% at the same cost. [Worker-state results](experiments/gateway_handoff/DIVERSE_RESULTS.md) · [Poster figure](experiments/gateway_handoff/results/diversity/diverse-routing.pdf) · [Research note (PDF)](experiments/gateway_handoff/paper.pdf) · [Code and data](experiments/gateway_handoff/README.md)

The small model is [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
the big one [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct),
measured on GSM8K test (1319 questions) and MATH-500 (500 questions).

The new [gateway baseline for experiment (2)](#gateway-baseline-experiment-2)
adds a separate controller and a 3B middle worker. The historical results below
remain the original two-worker measurements.

The earlier ridge gateway saved 30.40% of weighted output cost and lost 4.60 accuracy points relative to direct 7B. The project comparison examines which questions benefited from 7B and how the result compares with hard budgets, prefix transfer, optimal stopping and trained handoffs. [Research note (PDF)](experiments/gateway_final/comparison/paper.pdf) · [Figures, estimates and data](experiments/gateway_final/comparison/README.md)

Everything in this repo is measurement and analysis. No GPU is needed to rebuild
any table or plot here: every generation is saved under `results/`.

## The cost rule

Everything is scored against one rule:

```
cost = (small model tokens) x 1  +  (big model tokens) x c_b        c_b = 5 by default
```

`c_b = 5` is roughly the size ratio of the two models, and `c_b` is swept over
3 / 5 / 10. **Every small token counts, including tokens that were generated and
then thrown away.** If the small model writes a whole answer and the question is
then sent to the big model anyway, the small answer is still paid for — it was
already spent. That rule drives most of the results below.

Two reference points per dataset, both at `c_b = 5`. "Big alone" never runs the
small model, so it is the system any router has to beat:

| Dataset | small alone | big alone |
|---|---|---|
| GSM8K | 74.91% at cost 311.4 | 91.74% at cost 1460.8 |
| MATH-500 | 54.80% at cost 610.8 | 76.40% at cost 3119.6 |

## Where the project stands

Three phases have run, each pre-registered before any generation (`prereg/`):

| Phase | What it did | Pre-registration |
|---|---|---|
| Week 1 | Each model alone on each dataset, four runs | `prereg/PREREG.md` |
| Week 2 | Handoff at 25/50/75% cuts, the hindsight ceiling, log-prob routers | `prereg/PREREG_week2.md` |
| Week 2b | Sample-agreement routers, fixed-budget readout, GRPO and AWQ feasibility | `prereg/PREREG_week2b.md` |
| Week 3 | Whether agreement survives truncating the samples (it does not) | `prereg/PREREG_week3.md` |
| Week 4 | Majority-vote, random-routing and bootstrap baselines for the RL proposal | none — see note under finding 10 |
| Week 5 | A train/dev/test protocol, sized from the Week 4 power analysis | `prereg/PROTOCOL.md` |

### Week 1 — the two models alone

| Model | Dataset | Accuracy (%) | Mean generated tokens | n |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | GSM8K | 74.91 | 311.4 | 1319 |
| Qwen2.5-7B-Instruct | GSM8K | 91.74 | 292.2 | 1319 |
| Qwen2.5-1.5B-Instruct | MATH-500 | 54.80 | 610.8 | 500 |
| Qwen2.5-7B-Instruct | MATH-500 | 76.40 | 623.9 | 500 |

`tables/baselines.csv`. These line up with Qwen's published figures, which is what
says the prompt, chat template and scoring are set up correctly:

| Model | Dataset | Ours (%) | Published (%) | Published benchmark | Difference |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | GSM8K | 74.91 | 73.2 | GSM8K | +1.71 |
| Qwen2.5-7B-Instruct | GSM8K | 91.74 | 91.6 | GSM8K | +0.14 |
| Qwen2.5-1.5B-Instruct | MATH-500 | 54.80 | 55.2 | MATH | −0.40 |
| Qwen2.5-7B-Instruct | MATH-500 | 76.40 | 75.5 | MATH | +0.90 |

Source: the Qwen2.5-LLM blog post, <https://qwenlm.github.io/blog/qwen2.5-llm/>
(the same tables appear in the Qwen2.5 Technical Report,
[arXiv:2412.15115](https://arxiv.org/abs/2412.15115)). `tables/reference_check.csv`.

Two caveats on that table: Qwen's MATH column is the **full MATH** benchmark, and
MATH-500 is a 500-problem subset of it, so the two are close but not the same
measurement. And Qwen evaluated with their own harness and prompt, while this repo
uses one fixed prompt and a 2048-token cap.

### What Weeks 2 and 2b established

Please do not re-derive these.

**1. The big model copies the small model's mistakes.** Continuing from a cut-off
small-model answer succeeds almost always if the small model's full answer was
right (97–99%), and usually fails if it was wrong (27–64%, worse the longer the
prefix). So the value is entirely in *knowing when the small model is wrong*.
`tables/handoff.csv`.

**2. The hindsight ceiling is far cheaper than the big model.** Picking the
cheapest option that happens to be correct, per question, reaches 95.83% at cost
545 on GSM8K and 83.80% at cost 1758 on MATH-500 — both above big-alone accuracy at
a third to half the cost. It picks "small alone" for 75% of GSM8K questions. That is
an oracle, not reachable, but it is the gap worth chasing. `tables/ceiling.csv`.

**3. Log-prob confidence features are mediocre.** Seven features of the small
model's own answer (mean and min token log-prob, log-prob inside the `\boxed{}`
answer, length, whether a box exists, whether it hit the token cap, question
length) predict "small answer is right" at AUC 0.8001 (GSM8K) / 0.8673 (MATH-500).
Routers built on them never beat big alone on cost. `tables/w2_router2_auc.csv`.

**4. Sample agreement is much better, and is the live result.** Draw k extra
samples from the small model (temperature 0.7, top_p 0.95) and measure what
fraction give an answer equivalent to its greedy answer:

| Dataset | k | AUC for "greedy answer is right" | Mean agreement | Mean extra tokens |
|---|---|---|---|---|
| GSM8K | 2 | 0.8666 | 0.696 | 594.9 |
| GSM8K | 3 | 0.8957 | 0.698 | 892.2 |
| GSM8K | 4 | 0.9093 | 0.697 | 1194.4 |
| MATH-500 | 2 | 0.8952 | 0.495 | 1170.4 |
| MATH-500 | 3 | 0.9322 | 0.492 | 1767.3 |
| MATH-500 | 4 | 0.9412 | 0.494 | 2365.1 |

`tables/w2b_agreement_auc.csv`, `tables/w2b_agreement_stats.csv`.

**5. But agreement is priced out of every tight budget.** The extra samples are
charged in full, so a router using them starts at a floor cost before it routes
anything: 906.3 (GSM8K k=2) up to 1505.8 (k=4), against a big-alone cost of 1460.8.
At k=4 on GSM8K the floor exceeds even the 100% budget. Where the readout shows
exactly 74.91 or 54.80, the router could only afford to keep every question — it
degenerated into "small alone, plus wasted samples". `tables/w2b_budget_readout.csv`.

**So the best signal found so far is the one that cannot currently be afforded.**

**6. Truncating the samples destroys the signal — the cheap-agreement direction is
closed.** Cutting each sample to its first N tokens and rescoring agreement under
six definitions (the shipped boxed rule, last numeric literal, last number after an
`=`, two model-free pairwise variants, and token 5-gram prefix overlap) leaves
**nothing usable below the cost of the full samples**. On GSM8K the best point under
extra cost 400 reaches AUC **0.6386**; the cheapest point that beats the 7 log-prob
features is AUC 0.8014 at extra cost 519 — statistically the same as the **0.8001
those features give for free**. On MATH-500 nothing beats the free log-prob
baseline at any truncation at all.

The mechanism is clean and is the real result: **AUC tracks the fraction of samples
that have finished.** On GSM8K no sample finishes within 50 tokens and AUC is exactly
chance; at N=300, 58.8% have finished and AUC reaches 0.8248. Agreement is not a
property of partial reasoning that happens to be measurable early — it only exists
once a sample has produced an answer, and a truncated sample pays tokens for
almost nothing. Two incidental findings: `prefix_overlap` is the strongest cheap
definition on both datasets, not the weakest as predicted, and the `=`-based
extractor added by Amendment 1 did not beat the naive one. `tables/w3_trunc_agreement_auc.csv`,
`plots/w3_trunc_auc_vs_cost_*.png`.

**7. GRPO and AWQ are feasible but unproven.** A 50-step GRPO feasibility test ran
at 31.6 s/step and 11.3 GiB peak, putting a 500-step run at about 4.4 hours. Eval
accuracy moved 68 → 69 on 200 held-out questions, which at 50 steps means nothing
either way. AWQ 4-bit 7B scored 92.5 on those ids at 13.5 GiB peak. No adapters
were kept. `tables/w2b_grpo_summary.csv`, `tables/w2b_awq_memory.csv`,
`grpo_logs/`.

**8. Small-model self-consistency does not approach the big model.** Majority vote
over the four recorded samples, clustered by answer equivalence, tops out at
**80.29 at cost 1505.8** on GSM8K and **63.00 at cost 2975.9** on MATH-500 — that
is **11.45 and 13.40 points below big alone** while costing the same or more
(91.74 at 1460.8; 76.40 at 3119.6). Every vote point also loses to blind random
routing at equal cost, by 4.35–8.89 points on GSM8K and 5.01–12.16 on MATH-500.
Scaling the small model's own test-time compute is therefore not a substitute for
calling the big model, which is the premise the routing work rests on. Two rows
are identities rather than measurements and serve as checks: `vote@2` equals
`vote@1` and `greedy+vote@1` equals small alone, because a two-way tie breaks to
the earliest voter. `tables/w4_selfconsistency.csv`.

**9. The Week 2 routers beat random routing, but not where they were operated.** A
router that escalates a random p-fraction of questions, with no signal at all,
traces a straight line between small alone and big alone. Measured against that
line at equal cost, **not one Week 2 operating point wins**: they either cost more
than big alone outright or fall below the line (Router 2 on GSM8K: 91.21 at 1445.6,
versus 91.51 for coin-flipping). This is an artifact of the operating-point rule —
"cheapest point within 1 point of big alone" — which drags every router into the
corner where the random line has already arrived. Judged on the whole cross-fitted
curve the picture reverses: on GSM8K all five routers beat the line significantly
in the middle of the budget range, best **Router 2 at +3.22 points [+2.02, +4.44]**
(84.00 at cost 712.9); on MATH-500 only Router 2 (**+4.35 [+1.81, +6.87]**) and
Router 1b/mean-logprob (+2.90 [+0.57, +5.22]) clear it. The log-prob signal is real
and worth about 3–4 points, but only at roughly half the big-alone budget. Those
intervals resample the line's own endpoints, so they are paired intervals on the
gap, not comparisons against a fixed number. `tables/w4_random_routing.csv`,
`tables/w4_curve_vs_random.csv`, `tables/w4_curve_gap_ci.csv`,
`tables/w4_router_vs_random.csv`.

**10. The test sets are an order of magnitude too small for the differences being
discussed.** A paired bootstrap (B=10000, seed 20261116) puts 95% intervals of
**±1.5 to ±2.4 points on GSM8K and ±3.3 to ±4.4 on MATH-500** around every system.
`big alone` versus `Router 2` on GSM8K is **+0.53 [−0.45, +1.52]** — not
significant, so Router 2 genuinely matches big-alone accuracy rather than falling
just short of it. On MATH-500 almost no router-versus-router or router-versus-big
difference survives at all. A McNemar power calculation gives the size needed for
80% power at a 1-point difference, and the requirement scales with how often the
two systems *disagree*, so it has to be read per pair rather than in aggregate. For
the comparisons that actually matter — systems that fail on largely the same
questions — it is **2,559 questions for Router 2 versus big alone on GSM8K** (have
1319) and **4,239 on MATH-500** (have 500); ceiling versus big alone needs 3,214
and 5,809. Across all 171 pairs the median is 11,426 and 14,756, but that number is
inflated by pairs of unrelated systems and is not the one to quote. So the shortfall
is a factor of about 2 on GSM8K and 8–12 on MATH-500, not the order of magnitude the
aggregate suggests. GSM8K's test split has only 1319 questions in it, so closing
even the 2x gap means pooling the datasets or evaluating on held-out train
questions. Separately, a single realization
of random routing has an accuracy SD of up to 1.19 points, which is a floor on what
any single-run comparison can mean. The practical consequence is that sub-2-point
claims on these two test sets are not measurable, whatever the protocol.
`tables/w4_bootstrap_ci.csv`, `tables/w4_bootstrap_pairs.csv`, `tables/w4_power.csv`.

These three were run as descriptive controls for the RL proposal, not as hypothesis
tests, and no pre-registration was written for them. Random routing and the
bootstrap are analytic given the recorded data and have no free parameters to tune;
self-consistency has no tuning either, though a prediction could fairly have been
registered for it and was not. Finding 9's operating-point-versus-curve split was
not anticipated and was found while reading the first output, so it should be
treated as exploratory until it is re-tested on data these routers were not fitted
against.

One accounting note, since the numbers look inconsistent otherwise. Two cost rules
coexist in this repo, both correct for their own protocol: `analyze.py` bills a
handoff only for the small **prefix** actually generated, while `routers.py` bills
the **full** small answer, because a router only decides once it has seen it. So
`handoff 25%` on GSM8K is cost 1309.3 in `strategy_points.csv` and 1553.3 in the
Week 2 router tables. `tables/w4_bootstrap_ci.csv` carries a `cost_accounting`
column naming which rule priced each row.

## Open work

Truncation was the live question and is now answered, negatively (finding 6). The
useful consequence is that **agreement is only worth its price at full length**, so
any future attempt to afford it has to attack the *number* of samples or the
*routing*, not the length of each sample. Two directions that remain open in that
shape: spending samples only on questions a free signal already flags as doubtful,
which makes the cost conditional rather than fixed; and asking whether the big
model needs the small model's answer at all once it has been decided to call it.

Smaller CPU-only directions, roughly in order of how much they would help:

1. ~~**Confidence intervals and power.**~~ Done in Week 4, finding 10. The answer
   was worse than expected: the intervals are ±1.5–4.4 points, and resolving a
   1-point difference between two *similar* systems needs about 2.6k questions on
   GSM8K and 4.2k on MATH-500 — 2x and 8x what the original sets hold. Addressed in
   Week 5 by `prereg/PROTOCOL.md`, which sizes a 3,473-question GSM8K test split and
   a 4,500-question MATH one from the unused train pools. Those splits exist but no
   model has been run on them yet, so this is unblocked rather than done.
2. **Cost-model sensitivity.** Everything assumes `c_b = 5` and that a router pays
   for the full small answer. Sweep both and see which conclusions survive.
3. **Feature ablation on the supervised router.** Which of the 7 log-prob features
   carry the AUC, and what happens when agreement is added as an 8th.
4. **Ceiling decomposition.** The oracle picks "small alone" for 75% of GSM8K. How
   much of its advantage is reachable by any rule that only sees the small model's
   own output?

## Layout

```
data/                   the two original question sets, with stable ids; frozen
data/splits/            the train/dev/test protocol (see prereg/PROTOCOL.md),
                        built by make_splits.py with every id recorded in
                        manifest.json. No model has been run on these yet
results/raw/            generations as produced, before scoring. small-* and big-*
                        carry token ids; small-samples4-* holds the 4 sampled
                        answers per question with per-sample token counts;
                        small-w1-scored-* holds per-token log-probs
results/scored/         every run scored: one row per question with `correct`.
                        small-*/big-* are each model alone; handoff{25,50,75}-* are
                        the big model continuing from a cut-off small answer, and
                        carry prefix_text, small_tokens_before_cut and big_tokens;
                        small-logprobs-* is a rerun used only to measure run noise;
                        awq7b-eval200 is the AWQ check on 200 ids
results/features/       the 7 log-prob features per question
tables/                 every table produced so far
plots/                  cost-vs-accuracy plots and the GRPO reward curve
prereg/                 the three pre-registrations, each written before its phase
                        ran, with the predictions scored afterwards, plus
                        PROTOCOL.md: the split rules every later week follows
grpo_logs/              training logs from the 50-step feasibility test, no adapters
scripts/                all code, flat; CPU-only unless marked GPU below
```

`results/raw/*.jsonl` has one JSON object per question: the id, the gold answer, the
exact prompt sent, the output text, the generated token count and ids, and vLLM's
finish reason. Runs produced on Modal (`modal_gen.py`) add `split`, `vllm_version`
and `gpu`, so a table can be checked for mixing two generation stacks. The scored files add `correct` and `score_note`, and drop token ids
to stay small. Raw generations are written before anything is scored, and rewritten
every 256 questions, so an interrupted run keeps the work it had done.

### Scripts

CPU only, and these rebuild everything in `tables/` and `plots/`:

| Script | Writes |
|---|---|
| `summarize_baselines.py` | `baselines.csv`, `reference_check.csv` |
| `features.py` | `results/features/*.csv` (tokenizer only, no model weights) |
| `analyze.py` | `joined_*.csv`, `baselines.csv`, `handoff.csv`, `ceiling.csv`, `strategy_points.csv`, `math500_by_level.csv`, `predictions_vs_actual.csv` |
| `routers.py` | `w2_router_curves.csv`, `w2_operating_points.csv`, `w2_router2_auc.csv` |
| `router3.py` | `w2b_router3_curves.csv`, `w2b_router3_operating_points.csv`, `w2b_agreement_auc.csv`, `w2b_agreement_stats.csv` |
| `budget_readout.py` | `w2b_budget_readout.csv` |
| `trunc_agreement.py` | `w3_trunc_agreement_auc.csv` (needs the tokenizer) |
| `ceiling_breakdown.py` | `w2_ceiling_choice_counts.csv`, `w2_small_wrong_rescue.csv` |
| `run_noise.py` | `w2_run_noise.csv` |
| `consistency_check_w2.py` | `w2_logprob_alignment.csv` (tokenizer only) |
| `week2_summary.py` | `w2_predictions_vs_actual.csv`, `w2_success.csv` |
| `week2b_summary.py` | `w2b_grpo_summary.csv`, `w2b_awq_memory.csv`, `w2b_predictions_vs_actual.csv` |
| `week3_summary.py` | `w3_predictions_vs_actual.csv` |
| `make_splits.py` | `data/splits/*.jsonl`, `data/splits/manifest.json` |
| `selfconsistency.py` | `w4_selfconsistency.csv`, `w4_vote_percorrect.csv` |
| `random_routing.py` | `w4_random_routing.csv`, `w4_router_vs_random.csv`, `w4_curve_vs_random.csv` |
| `bootstrap_ci.py` | `w4_bootstrap_ci.csv`, `w4_bootstrap_pairs.csv`, `w4_power.csv`, `w4_curve_gap_ci.csv` |
| `stack_and_pool.py` | `w5_stack_vs_pool.csv` |
| `week5_baselines.py` | `w5_baselines.csv`, `w5_baseline_pairs.csv`, `w5_baseline_mixtures.csv`, `w5_ceiling.csv`, `w5_pool_check.csv`, `w5_baseline_by_level.csv` |
| `plots.py`, `plots_week2.py`, `plots_week2b.py`, `plots_week3.py`, `plots_week5.py`, `plot_grpo.py` | `plots/*.png` |
| `common.py` | paths, model ids, generation settings, prompt construction, cutting, split paths |

`analyze.py` and `summarize_baselines.py` both write `baselines.csv` and agree on
it; only `summarize_baselines.py` also produces the reference check against Qwen's
published numbers.

GPU and model weights required — included to show exactly how the data was
produced, and not needed to rebuild anything:

`run_gen.py`, `run_samples.py`, `score_w1_logprobs.py`, `grpo_train.py`,
`grpo_eval.py`, `grpo_data.py`, `awq_check.py`.

`modal_gen.py`, `modal_serve.py` and `serve_check.py` are the exceptions: the GPU
work happens in Modal containers, so the machine you launch them from needs no GPU
just `requirements-modal.txt`.

`score.py` is CPU-only but scores a raw run, so it is listed with generation.

## Setup

The analysis environment is CPU-only and is all you need to rebuild every table:

`scripts/run_gateway.py` uses `datetime.UTC`, which needs **Python 3.11 or newer**;
Modal's client also drops 3.10 at version 1.7.0. The 3.10 line below is what the
Week 1-4 work was built with and is kept for reference, but a fresh environment
should be 3.11+ or the gateway will not import.

```bash
conda create -y -n deeprl10703 python=3.12
conda activate deeprl10703
pip install -r requirements.txt
```

To run generation on Modal instead of a local GPU, add `requirements-modal.txt`
instead of the GPU stack; the vLLM version the containers use is pinned inside
`scripts/modal_gen.py`, and nothing GPU-related installs locally.

For the GPU generation and training scripts, add `requirements-gpu.txt` on top;
read it first, because vLLM is pinned to 0.19.1 for a CUDA 12 vs CUDA 13 driver
constraint. Those packages will not install on a machine without a CUDA GPU.

Model weights are not in this repo. They download from Hugging Face on the first
GPU run (about 3 GB for the 1.5B, about 15 GB for the 7B). To keep them out of your
home directory:

```bash
export HF_HOME=/path/with/space/hf_cache
```

## Rebuilding the analysis

Scripts resolve paths relative to the repo root, so they run in place from
anywhere. They overwrite `tables/`, `results/features/` and `plots/`, all of which
are committed — so `git diff` is the check, and `git checkout -- tables/` is the
undo. No need to snapshot anything by hand.

Order matters: `features.py` writes the features `routers.py` reads, `analyze.py`
produces `strategy_points.csv`, `routers.py` produces the Week 2 curves, and
`budget_readout.py` reads both plus `router3.py`'s curves. This is the whole chain,
in a working order:

```bash
python scripts/summarize_baselines.py
python scripts/features.py
python scripts/analyze.py
python scripts/routers.py
python scripts/router3.py
python scripts/budget_readout.py
python scripts/ceiling_breakdown.py
python scripts/run_noise.py
python scripts/consistency_check_w2.py
python scripts/week2_summary.py
python scripts/week2b_summary.py
python scripts/trunc_agreement.py
python scripts/week3_summary.py
python scripts/selfconsistency.py
python scripts/random_routing.py
python scripts/bootstrap_ci.py
python scripts/plots.py && python scripts/plots_week2.py && python scripts/plots_week2b.py
python scripts/plots_week3.py && python scripts/plot_grpo.py
```

`trunc_agreement.py` is the slowest step at roughly two minutes, because it runs
math-verify over every (sample, greedy) pair at seven truncation lengths; the rest
are seconds.

Then confirm nothing moved. `tables/` should be completely unchanged; only the
PNGs in `plots/` are expected to differ, because matplotlib output is not
byte-reproducible:

```bash
git status --short tables/ results/features/
```

### Checking your environment

In the environment `requirements.txt` describes, rebuilding the full chain
reproduces **all 26 tables byte for byte**, and `results/features/*.csv` too.
Verified on 2026-11-16 on macOS arm64, python 3.10.22, pandas 2.3.3, numpy 2.2.6,
scikit-learn 1.7.2, math-verify 0.9.0. So a table that comes out different is your
change, not a path or environment problem — with one exception, worth knowing before
it costs you a day.

**The one dependency that silently changes the numbers.** `math-verify` decides
whether two answers are mathematically equal, and it works through
`latex2sympy2_extended` → `antlr4` → `sympy`. Pinning `math-verify` does not pin
those. On `antlr4-python3-runtime` **4.9.3**, ANTLR mis-parses some `\boxed{}`
expressions that **4.13.2** handles, so about 21 of 5,276 sample-answer comparisons
on GSM8K come out non-equivalent when they should match. The effect:

| Table | Change under antlr4 4.9.3 |
|---|---|
| `w2b_agreement_auc.csv` | 0.0025 AUC (GSM8K k=4: 0.9093 → 0.9068) |
| `w2b_agreement_stats.csv` | 0.004 mean agreement |
| `w2b_budget_readout.csv` | 0.15 accuracy points |
| `w2b_predictions_vs_actual.csv` | 0.0025 (it reports the agreement AUCs) |
| `w2b_router3_curves.csv` | 20.8 mean cost |
| `w2b_router3_operating_points.csv` | 0.23 accuracy points, 109.2 mean cost |

`requirements.txt` now pins `antlr4-python3-runtime`, `latex2sympy2_extended` and
`sympy` for this reason.

**Why it fails quietly.** It only affects **answer-against-answer** equivalence — a
sample's answer against the greedy answer, where both sides are free-form model
text. Scoring an answer against the **gold** answer is unaffected: re-scoring every
saved generation reproduces all four Week 1 accuracies with **zero** flips in 3,638
answers. So the headline numbers look perfect while the agreement tables drift.

**The trap.** `omegaconf` pins `antlr4-python3-runtime==4.9.*`, so any environment
with omegaconf in it — Hydra projects, many RL setups — holds the version that
produces wrong agreement numbers. Use the dedicated `deeprl10703` environment rather
than installing these packages into an existing one.

**What else does not matter.** Everything other than that stack is irrelevant to the
committed numbers: the full chain also reproduces all 26 tables byte for byte on
python 3.13 with pandas 3.0, numpy 2.4 and scikit-learn 1.8, once antlr4 is 4.13.2.
Only `results/features/*.csv` moves there, by 2e-16 — floating-point last-bit noise.
That is why the non-equivalence packages carry version floors rather than pins.

**Reading a drift, if you get one.** 39 of the 42 Router 3 operating points keep
identical accuracy even under the bad antlr4, and the largest accuracy change
anywhere is 0.23 points, well inside the 1.60-point run-to-run noise already
measured on MATH-500. The 109.2 cost change is not 109 units of error: the
cross-fitted operating point picks a threshold by discrete argmin, so a handful of
flipped pairs can tip which threshold wins and change the routing mix in one step,
and that shift is then multiplied by `c_b = 10`.

Plots are a separate matter: matplotlib PNG output is not byte-reproducible across
versions, so regenerated plots always differ as files even when they are visually
identical. Do not read a plot diff as a result changing.

**The sklearn warnings are noise.** A full run prints around a thousand
`RuntimeWarning: overflow / divide by zero / invalid value encountered in matmul`
lines from `sklearn/utils/extmath.py`, raised inside the logistic solver's line
search in `routers.py`, `router3.py` and `budget_readout.py`. They are not a data
or fitting problem: the features are finite and already standardised inside
`fit_models` (max |z| is 13.7), every fit converges in about 14 of its 2000 allowed
iterations with no `ConvergenceWarning` and coefficients around 1, and the tables
come out bit-identical. Silence them with `python -W ignore::RuntimeWarning` if they
get in the way; do not "fix" them by changing the model, which would change the
committed Router 2 numbers.

The tables committed here are the ones produced in the environment the
pre-registered predictions were scored against, and should stay the results of
record.

### Note on paths, if you are comparing against the handover package

This repo was assembled from a Week 1 repo plus a Week 2/2b handover package that
used a different layout. Reconciling them needed two changes worth knowing about:

- Results moved from `results/baselines/{raw,scored}/` to `results/{raw,scored}/`,
  which is what every analysis script expects. The Week 1 generations are the same
  files — verified identical in content, ids, output text, token counts and
  per-question `correct`.
- Four scripts read the pre-registration JSONs and the GRPO logs from paths the
  handover package had flattened, and failed or silently skipped on arrival.
  `common.py` now exports `PREREG` and `GRPO_LOGS`, and `analyze.py`,
  `week2_summary.py`, `week2b_summary.py` and `plot_grpo.py` use them. `analyze.py`
  in particular guarded its read with `if pred_file.exists()`, so
  `predictions_vs_actual.csv` was being skipped rather than rebuilt; it reproduces
  identically now that the path resolves.

## Generation settings

The historical reference runs use these settings:

| Setting | Value |
|---|---|
| Engine | vLLM |
| Decoding | greedy (`temperature=0`), except the sampled runs |
| Sampling (`small-samples4-*`) | `temperature=0.7`, `top_p=0.95`, seed 20261104 |
| `max_tokens` | 2048 |
| `max_model_len` | 4096 |
| `gpu_memory_utilization` | 0.85 |
| Chat template | each model's own, via `tokenizer.apply_chat_template(..., add_generation_prompt=True)` |

The user message is the question, a newline, then exactly:

```
Please reason step by step, and put your final answer within \boxed{}.
```

So the full prompt for a GSM8K question is:

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
<QUESTION>
Please reason step by step, and put your final answer within \boxed{}.<|im_end|>
<|im_start|>assistant
```

Seeds, recorded up front: half split `20261104`, sampling `20261104`, GRPO train
subset `20261104`, GRPO eval subset `20261105`.

### Scoring

Answers are scored with [`math-verify`](https://pypi.org/project/math-verify/),
which compares the final `\boxed{...}` answer against the gold answer and accepts
mathematically equivalent forms, so `\frac{1}{2}` and `0.5` both count. An output
with no parseable answer counts as wrong, and as disagreeing. The gold answer is the
number after `####` for GSM8K, and the `answer` field for MATH-500.

### Cross-fitting

Any threshold or model fitted to the data is cross-fitted on two halves: fitted on
one half, applied to the other, and vice versa, so no question is ever judged by a
rule that has seen it. The split seed is `20261104`. **Reuse it**, or new numbers
will not be comparable with the tables here.

## Reproducing the generations

The question sets are committed, so this step is only needed to rebuild them:

```bash
python scripts/prepare_data.py
```

Each run generates first and scores second, so scoring can be redone without a GPU.
`run_gen.py` refuses to start unless exactly one GPU is visible and
`CUDA_VISIBLE_DEVICES` is `1`; change that guard if your machine differs.

```bash
# the four Week 1 runs, one at a time (each loads a model; do not run in parallel)
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset gsm8k   --model small --run-name small-gsm8k
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset math500 --model small --run-name small-math500
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset gsm8k   --model big   --run-name big-gsm8k
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset math500 --model big   --run-name big-math500

# score each run
python scripts/score.py --run small-gsm8k
```

A quick end-to-end check on 8 questions, about two minutes:

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset gsm8k --model small \
    --run-name smoke-small-gsm8k --max-questions 8
python scripts/score.py --run smoke-small-gsm8k
```

Smoke outputs are gitignored.

### Generation on Modal

`modal_gen.py` runs the same greedy generation in Modal containers, one model per
container with a whole GPU each, so there is no `gpu_memory_utilization` to split
and no local GPU needed. It writes to a Modal volume; bring the file down and score
it exactly as a local run.

These generations are **not** comparable to the Week 1-4 numbers. Those came from
vLLM 0.19.1 on the lab box, which driver 530 requires; Modal has current drivers,
so the pin is dropped and batched greedy decoding is not bit-for-bit stable across
versions. Every row records `vllm_version` and `gpu` so a mixed table is detectable.

```bash
modal run scripts/modal_gen.py --model small --dataset gsm8k --split dev
```

Then down and scored:

```bash
modal volume get handoff-rl-results small-gsm8k-dev.jsonl results/raw/
```

```bash
python scripts/score.py --run small-gsm8k-dev
```

`--limit 8` first, as a two-minute end-to-end check that costs almost nothing:

```bash
modal run scripts/modal_gen.py --model small --dataset gsm8k --split dev --limit 8
```

Three models (`small`, `medium`, `large`) over two datasets (`gsm8k`, `math`) and three
splits (`train`, `dev`, `test`) is eighteen runs. Do `dev` before `test`: every
selection decision belongs on `dev`, and `test` is read once per claim
(`prereg/PROTOCOL.md`). `modal_gen.py` refuses to overwrite a run already in
`results/raw/`, so a repeat needs `--run-name`.

Add `--logprobs` for the runs whose outputs feed `features.py`; it saves the
log-prob of each generated token and does not change decoding, which stays greedy.

### Model workers for the gateway

`modal_serve.py` deploys the three models as live OpenAI-compatible endpoints, one
container each. This is the path the decision-model gateway routes to; it is **not**
the path report numbers come from, and the gap is measured rather than assumed.
`gsm8k-train-04730` through both paths gives an identical 103-token prompt, the same
model, temperature 0 and the same correct answer, in **425** completion tokens
served against **443** batched. The difference is real, and it is on the project's
own cost axis. Its *cause* is not established: both runs predate the
`--generation-config vllm` fix noted below, and offline `LLM()` and `vllm serve` may
apply a model's own sampling defaults differently, so batch composition is only one
candidate among several. Both numbers need re-measuring now that the sampling path
is pinned. Until then it is a reason to keep served and batched figures in separate
tables, not a measurement of batching.

**The sampling defaults are the trap underneath that.** Qwen2.5-Instruct ships a
`generation_config.json` with `do_sample`, temperature 0.7, top_p 0.8, top_k 20 and
a `repetition_penalty` of 1.1 for the 1.5B and 1.05 for the 3B and 7B. Current vLLM
reads that file by default. Asking for `temperature: 0` overrides the temperature
but **not** the repetition penalty, which reweights the logits and therefore changes
which token is argmax, so "greedy" decoding silently stops being greedy, by a
different amount per model. Both Modal paths now pass `generation_config=vllm` to
ignore the file, matching what `gateway_workers.py` already did locally. Any run
produced before that is on a different sampling path.

Measurements come from `modal_gen.py`, which batches a fixed split in a fixed order.
Both read their vllm pin, model ids and decoding settings from `common.py`, so the
demo cannot drift further from the measurements than this.

```bash
modal deploy scripts/modal_serve.py
```

One URL per model, each requiring a Modal proxy-auth token, so the credits behind
them are not public. `model` in the request body is the short key (`small`, `medium`
or `large`), not the Hugging Face id; each server answers to its own key only.

Four things a caller has to get right, none of them enforceable server-side:

- send `temperature: 0` and `max_tokens: 2048` on every request. Serving takes
  these per request, so omitting them silently gets vllm's defaults instead of this
  project's. `modal_serve.REQUEST_DEFAULTS` is importable.
- build the user message with `common.user_message(question)`, which appends the
  fixed `INSTRUCTION`. The server applies the chat template; applying it in the
  caller too would apply it twice.
- keep the workers warm for the length of a routing run. `min_containers` is 0, so
  an idle worker scales down after `scaledown_window` (5 min) and the next request
  to it pays a full cold start, measured at 150 s, 194 s and 256 s for the 1.5B, 3B
  and 7B. A router that returns to a worker after a gap would pay that repeatedly,
  which is worse than the ~110 s a local reload costs. Serving only beats loading
  in-process if all three stay resident, and three resident GPUs bill while idle.
  That is the trade to make deliberately, per run, not by default.
- treat HTTP 503 as "no container warm yet", not as failure. Modal servers do not
  queue requests the way functions queue inputs. Measured cold start for the 1.5B
  with weights already cached: about 150 s of 503s before the first 200. The 7B
  will be longer on its first boot, when it still has to pull ~15 GB.
- record `usage.completion_tokens` from every response. Tokens are the cost axis;
  latency is not.

`serve_check.py` is a standing check on all four, and a worked example for the
gateway. It sends one question from a split, retries the cold-start 503, and scores
the answer against the gold, so a worker returning fluent nonsense does not look
healthy:

```bash
python scripts/serve_check.py --url https://...modal.direct --model small
```

It needs `MODAL_KEY` and `MODAL_SECRET` in the environment, from a proxy-auth token.

### Pointing the gateway at the workers

`run_gateway.py --backend remote` forwards to the deployed endpoints instead of
loading models locally. The three backends are interchangeable: `mock` for
lifecycle and OOM drills, `vllm` for in-process models on a local GPU, `remote` for
the Modal workers.

```bash
export MODAL_KEY=... MODAL_SECRET=...
```

```bash
python scripts/run_gateway.py --backend remote --mode checkpoint --input data/splits/gsm8k_dev.jsonl --output-dir runs/gw-dev-remote --worker-url small=https://cadyh--handoff-rl-serve-small.us-east.modal.direct --worker-url medium=https://cadyh--handoff-rl-serve-medium.us-east.modal.direct --worker-url large=https://cadyh--handoff-rl-serve-large.us-east.modal.direct
```

`HANDOFF_WORKER_URLS` as a JSON object supplies the same map if you would rather not
repeat the flag. `modal_serve.WORKER_URLS` holds the current ones.

The remote path is a faithful translation, not an approximation. It posts
`prompt_token_ids` straight through as an integer array, asks for
`return_token_ids`, and every `SamplingParams` field the in-process backend sets has
a request-body equivalent, so `validate_output`'s token-level prefix check works
unchanged. Verified against vLLM 0.21.0: a prompt carrying a partial assistant turn
is continued rather than restarted, and
`decode(prompt_ids + token_ids) == decode(prompt_ids) + text` holds.

Two things it cannot carry over. Device memory is not observable from the gateway,
so the `memory` event reports `not_observable_remote` instead of a plausible zero.
And `load` wall time is remote queueing and cold-start time rather than a local
weight load, which the manifest records as
`timing_scope: remote_wall_includes_queue_and_cold_start`. Don't compare a remote
run's load timings against a local run's.

### Rough runtimes

On one RTX A5000 (24 GB): the 1.5B takes about 2 minutes on GSM8K and 1.5 minutes on
MATH-500; the 7B about 6 and 4 minutes. The 7B includes a one-off ~15 GB weight
download the first time.

## A note on exact reproducibility

Re-running generation reproduces these accuracies to within a few tenths of a point,
but not the output text word for word. vLLM's batched greedy decoding is not
bit-for-bit deterministic: which questions share a batch affects floating-point
reduction order, which occasionally flips a near-tied token and sends the rest of
that answer down a different path. Two runs of the same model with the same settings
differed by 1.60 points on MATH-500 and 0.08 on GSM8K
(`tables/w2_run_noise.csv`). The saved outputs in `results/` are the exact ones
behind every number here — work from them rather than regenerating.

## Gateway baseline: experiment (2)

`scripts/run_gateway.py` implements the inference-only gateway in
[`prereg/PLAN_gateway_midway.md`](prereg/PLAN_gateway_midway.md). The frozen
workers are Qwen2.5-1.5B, 3B, and 7B Instruct. The real backend uses
[Laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual)
on CPU for typed worker choices and vLLM for worker generation. It keeps one
worker process resident on the selected GPU and releases that process and its
engine children before loading another worker. A stay reuses the resident engine.

The shared scheduler supports these conditions:

| Condition | Arguments |
|---|---|
| Gateway 3 | defaults: `--mode checkpoint --workers small medium large` |
| Gateway 2 | `--workers small large` |
| Initial-only gateway | `--mode initial` |
| Fixed small / medium / large | `--mode fixed --fixed-worker small` (or `medium`, `large`) |
| Matched restricted gateway | `--workers small large --initial-worker small --upward-only` |

Defaults are a 256-token checkpoint, 2,048 total emitted tokens, a 4,096-token
worker context, and a 2,048-unit budget with weights 1/2/5. Each segment is capped
by all four limits. A partial final segment terminates the episode. For example,
fixed large can emit at most 409 tokens for 2,045 units at the default budget.
EOS terminates generation. A boxed expression alone does not. Invalid controller
choices and inference/context failures use the current legal worker, or the
cheapest legal worker at the start. Initial-only routing never changes workers.

Only the question, committed prefix, legal choices, current worker, token counts,
remaining budget and cost weights enter the controller. Labels and difficulty
metadata stay outside its requests. Same-worker continuation preserves token IDs.
Switches tokenize the exact accumulated text for the target worker. If a decoding
boundary rewrites committed text, the scheduler records a failed trajectory.
It also rejects other token/text mismatches.

### Check the scheduler without CUDA or model downloads

The mock backend uses a synthetic 24 GiB GPU capacity, worker-specific token IDs,
and deterministic text that depends on the actual mixed prefix. Its scripted
controller cycles through all six directed switches if the limits permit.
These are scheduler checks: mock characters, memory estimates and host timings
do not measure Qwen quality, actual VRAM requirements, or GPU latency. Accuracy
scoring of mock runs is disabled. Only Python 3.10+ and its standard library are
needed:

```bash
python -m unittest discover -s tests -p 'test_gateway.py' -v

python scripts/run_gateway.py --backend mock \
    --input data/splits/gsm8k_train.jsonl --limit 12 \
    --output-dir runs/gateway/mock-gsm8k

# A short exercise of all six directed handoffs.
python scripts/run_gateway.py --backend mock \
    --input data/splits/math_train.jsonl --limit 12 \
    --chunk-tokens 32 --max-tokens 224 --mock-eos-after 224 \
    --output-dir runs/gateway/mock-switches
```

Use `--mock-route-sequence small,large` for the two-worker mock condition.
`--mock-fail-worker large`, a smaller `--mock-gpu-mib`, or an invalid label in
`--mock-route-sequence` exercise worker failures, OOM handling and router fallback.
Those three affect only mock execution.

`--scripted-router` replays `--mock-route-sequence` against real workers, so the
directed-handoff check above can run on the Modal endpoints before the decision
model is ready. This is the stage 0 switch check in `prereg/PLAN_gateway_midway.md`:

```bash
python scripts/run_gateway.py --backend remote --scripted-router \
    --input data/splits/math_train.jsonl --limit 12 \
    --output-dir runs/gateway/switches-remote
```

The manifest then records `router: scripted`, the sequence it replayed, and no
router model, so a scripted run cannot be read later as a Laya one.

### Run real models on the GPU host

Install the existing analysis and GPU requirements plus `requirements-gateway.txt`
in the GPU environment. Mock checks do not establish whether real model inference
works. Start with the train integration sample and batch size one. Check that each
worker fits. Before the dev matrix, compare chunked and uninterrupted fixed-worker
outputs. Workers use BF16 and greedy decoding, with vLLM defaults
instead of model-specific generation overrides.

```bash
python -m pip install -r requirements.txt -r requirements-gpu.txt -r requirements-gateway.txt

# Select the physical GPU explicitly. On a one-card machine, use 0 in both places.
CUDA_VISIBLE_DEVICES=1 python scripts/run_gateway.py --backend vllm --gpu-device 1 \
    --input data/splits/gsm8k_train.jsonl --limit 12 --batch-size 1 \
    --output-dir runs/gateway/train-gsm8k-gateway3

# Reuse both the selected IDs and resolved model revisions for a matched control.
CUDA_VISIBLE_DEVICES=1 python scripts/run_gateway.py --backend vllm --gpu-device 1 \
    --input data/splits/gsm8k_train.jsonl \
    --ids-file runs/gateway/train-gsm8k-gateway3/ids.json \
    --revisions runs/gateway/train-gsm8k-gateway3/revisions.json \
    --mode fixed --fixed-worker medium --batch-size 1 \
    --output-dir runs/gateway/train-gsm8k-medium

# Score only after generation. This calls scripts/score.py:score_one.
python scripts/gateway_summary.py runs/gateway/train-gsm8k-gateway3 \
    --score-input data/splits/gsm8k_train.jsonl
```

Use `math_train.jsonl` for the other integration sample. For the pilot, select
100 rows from each dev split once. Reuse `ids.json` for every condition.
Sampling uses seed 10703 and proportional dataset/level/subject strata with
largest-remainder allocation. Keep test splits closed until the configuration
is frozen. The real backend resolves and records exact model revisions before
inference. Pass `revisions.json` to subsequent conditions to reuse them.

### Outputs and failure accounting

Each run requires a new output directory. Existing directories are refused.

| File | Contents |
|---|---|
| `manifest.json` | Configuration, input hash and IDs, source hashes, Git state, package versions, prompts, revisions, final run status |
| `ids.json`, `revisions.json` | Reusable question selection and checkpoint revisions |
| `raw.jsonl` | One row per scheduled question, final/partial text, token counters, termination and accounting status. No labels. |
| `events.jsonl` | Decision inputs, choices and fallbacks. Exact segment prompts and token IDs. Load, generation, queue, unload and memory events. |
| `summary.json` | Single-run cost, completion, routing, timing and failure summaries. Accuracy is null until real outputs are scored. |
| `scored.jsonl` | Optional post-generation labels and scores. Execution failures count incorrect and remain in the denominator. |

Raw rows are saved before model loading and after every batch. If a worker dies
without returning token counts, its observed cost is explicitly a lower bound.
That trajectory is not retried or completed by another worker. A batch OOM halves
the batch size for untouched questions. A one-sequence OOM aborts the run. All
scheduled questions remain in the saved results. Failed runs exit with status 2.
There is no automatic resume or output-cache replay.

The budget covers emitted worker tokens, including EOS/control tokens returned
by the engine and output rejected by continuation validation. Controller CPU
time, repeated input tokens, loading, unloading and combined prefill/decode time
are logged separately. Real peak memory is sampled device-wide with NVML every
100 ms. It can include other processes and miss shorter peaks. Memory must return
near its pre-load level before another worker loads. The scheduler measures
offline throughput, not interactive request latency. It does not expose separate
TTFT/prefill/decode timings. The single-run summaries do not establish a routing
gain on their own; the comparison below is what does.

### A note on what the Week 5 runs do not carry

The Week 5 dev runs were generated with `--logprobs`, but the committed copies have
`gen_logprobs` removed. The field was 72% of every row and 157 MB across the six
runs, nothing in the current analysis reads it, and the full outputs are still on
the `handoff-rl-results` Modal volume. Re-run with `--logprobs` to rebuild it, or
pull the originals off the volume. Everything the tables use, correctness, token
counts and finish reasons, is committed.

### The three endpoints on the new splits

`week5_baselines.py` is the Week 1 to 4 baseline table redrawn on the matched
splits with the 3B endpoint added. Nothing here is capped or checkpointed, so its
cost column is weighted emitted tokens with no budget, which is a different
accounting from the gateway conditions and never shares a table with them.

```bash
python scripts/week5_baselines.py --split dev
```

It requires the three models to cover the same questions, bootstraps them off one
shared index matrix, and adds three things the endpoints alone do not give:

- **Blind mixtures** on the 0.25 simplex, the control for what model mixing buys
  with no router. Computed from the standalone outcomes, so they cost no generation.
- **Routing headroom** (`w5_ceiling.csv`): correct if any model in the roster is,
  charged the cheapest model that got it right. Reported for small+large and for
  all three, with a paired interval on the difference, which is what answers
  whether the 3B tier raises the ceiling at all rather than just filling it in.
- **The GSM8K pool check** from `prereg/PROTOCOL.md`, on whichever split is passed.
  The registered version uses `test`; running it on `dev` bounds the shift slightly
  less tightly and spends no test read.

### The new splits score higher than Week 1, and why

The dev baselines came in well above the Week 1 numbers: the 1.5B at 86.33 on
GSM8K against 74.91, and 63.33 on MATH against MATH-500's 54.80. That is past the
bound the GSM8K pool check pre-registered, so both candidate causes were measured
rather than argued about.

Two things had changed at once. `stack_and_pool.py` separates them by re-running
the Week 1 question sets on the current stack, which makes the stack comparison
paired on identical questions and leaves the pool comparison at one fixed stack:

| | Week 1 | same questions, current stack | stack effect | new split | pool effect |
|---|---|---|---|---|---|
| GSM8K 1.5B | 74.91 | 74.00 | -0.91 [-2.12, +0.23] | 86.33 | **+12.34** +/-2.94 |
| GSM8K 7B | 91.74 | 91.89 | +0.15 | 95.53 | **+3.64** |
| MATH 1.5B | 54.80 | 57.20 | +2.40 [-0.20, +5.00] | 63.33 | **+6.13** +/-4.98 |
| MATH 7B | 76.40 | 75.20 | -1.20 [-3.60, +1.00] | 81.13 | **+5.93** +/-4.27 |

Every stack effect sits inside its interval, so **the Week 1-4 frozen numbers
stand** and nothing needs regenerating: the vllm upgrade and the
`generation_config` fix together move accuracy by less than the noise. The gap is
the question pool. The new splits are drawn from the datasets' train pools, and
those questions are substantially easier for these models than the held-out
benchmark questions, which is what the pool check was written to catch.

See `prereg/PROTOCOL.md` for what the pre-registered decision rule now requires,
including the consequence it did not anticipate: MATH `dev` and `test` are drawn
from different pools, so for MATH the dev-to-test transfer is across pools and
`test` should be expected to read roughly 6 points below `dev`.

All four stack effects are within noise and all four pool effects are real, on two
datasets and two model sizes, which is as clean as this separation gets.

Reproduce a re-measurement with the input-file form, which never touches the
frozen Week 1 outputs:

```bash
modal run scripts/modal_gen.py --model small --dataset gsm8k --split dev --input-path data/gsm8k_test.jsonl --run-name small-gsm8k-canonical-restack
```

### The shared stage 1 question sample

`prereg/stage1_ids_gsm8k.json` and `prereg/stage1_ids_math.json` fix the 100 dev
questions per dataset that every stage 1 condition runs on, drawn with seed 10703
and stratified by level and subject. Reproduce either with the committed code path:

```bash
python scripts/run_gateway.py --backend mock --mode fixed --fixed-worker small --input data/splits/gsm8k_dev.jsonl --limit 100 --seed 10703 --output-dir runs/idcheck
```

The `ids.json` that writes is identical to the committed file. Pass the committed
file to every real condition with `--ids-file`, so nobody's run draws its own
sample and the comparisons stay matched.

### Matched comparisons across runs

`gateway_compare.py` joins finished runs by question ID and writes the report
tables. Score each run first, then pass the directories:

```bash
python scripts/gateway_compare.py runs/s1-gsm8k-small runs/s1-gsm8k-medium runs/s1-gsm8k-large runs/s1-gsm8k-gw3
```

Conditions are grouped by dataset and must cover the same questions. A mismatch is
refused rather than quietly intersected, since the matched comparison is the whole
point of sharing one `ids.json`.

| Table | Contents |
|---|---|
| `w5_gateway_ci.csv` | Accuracy with a 95% paired bootstrap interval, achieved mean and p95 cost against the per-question cap, emitted tokens by model, completion and fallback rates, controller p50/p95 time, peak memory and run duration |
| `w5_gateway_pairs.csv` | Paired bootstrap difference for every pair of conditions |
| `w5_gateway_power.csv` | Discordance per pair, questions needed for 80% power at 1 point, and the difference the current n can actually resolve |
| `w5_blind_mixtures.csv` | The registered blind policies on the 0.25 simplex, with expected accuracy and cost |
| `w5_equal_cost_reference.csv` | Each routed condition against the blind reference interpolated at its achieved cost |
| `w5_gateway_routing.csv` | First worker, mean switches and transition counts |

B = 10000 resamples drawn from one shared index matrix per dataset, seed 20261116,
the same methodology as `bootstrap_ci.py`, so every difference is paired on the
same questions.

Blind mixtures need no extra generation. A blind policy picks its worker without
seeing the question, so its expected per-question correctness is the weighted mean
of the standalone outcomes and its cost the weighted mean of theirs. Where several
registered policies land on the same cost, the reference takes the most accurate of
them, which is the choice that cannot flatter the router. A routed condition whose
achieved cost falls outside the registered blind range is reported as having no
equal-cost comparison rather than compared against an extrapolation.

Dev intervals here are descriptive. At 100 questions the smallest paired difference
this design can resolve is roughly 5 to 8 points, so stage 1 establishes mechanics
and the claims need the expansion stage. The accuracy-versus-cost plot is still to
come, in its own `plots_week5.py` to match the other weeks.
