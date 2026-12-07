# handoff-rl — facts and figures for the final report

Written **Mon 2026-12-07, 12:33 PST** (phase started 12:16 PST). CPU only: no
training, no new generations, no changes to any training script. The team repo
was cloned read-only into a scratch folder; nothing was committed or pushed to it.

---

# PART A — facts

## A1. final7: the two runs after the importance-sampling fix

Both runs start from the same R-immediate adapter and differ **only in lambda**.
Settings (from `audit/final7-lam*.runlog` and `runs/main1/final7-lam*/train_summary.json`):
`--lr 2e-4 --beta 0.04 --eps-start 0 --micro-batch 1 --temperature 0.9
--max-completion-length 2048 --c-big 2210.64 --steps 25 --ckpt-every 25`,
`loss_type` unset (so TRL's default `dapo`), 8 prompts x 8 generations per step.

| | lambda = 0.1 | lambda = 1.0 |
|---|---|---|
| seed | **50204** | **50204** |
| steps completed | **25 / 25** | **25 / 25** |
| wall time | 42.9 min (103.0 s/step) | 40.2 min (96.5 s/step) |
| **MATH DEV (1,000) at step 25** | | |
| handoff rate | **0.0 %** | **0.0 %** |
| accuracy | **60.1 %** | **60.3 %** |
| mean cost | **562.1** | **551.5** |
| **GSM8K DEV (1,000) at step 25** | | |
| handoff rate | **0.0 %** | **0.0 %** |
| accuracy | **86.4 %** | **87.4 %** |
| mean cost | **234.1** | **272.3** |
| **`sampling/importance_sampling_ratio`** | | |
| mean of the 25 per-step means | **0.888** | **0.906** |
| range of the per-step means | 0.772 – 0.999 | 0.779 – 1.102 |
| min of the per-step minima | **0.000** | **0.000** |
| max of the per-step maxima | 2.992 | 2.983 |

Sources: handoff rate / accuracy / cost computed from
`runs/main1/eval_final7-lam{0.1,1.0}-ckpt25_{math,gsm8k}.jsonl` (1,000 rows each);
IS ratios parsed from the 25 TRL log lines in `audit/final7-lam*.runlog`.

**On the minimum of 0.000.** This is *not* the old bug coming back. TRL's
`vllm_importance_sampling_clip_max` defaults to **3.0** and in `sequence_mask`
mode any sequence whose ratio exceeds it is set to exactly 0. The largest ratio
observed in either run is 2.99, right at that ceiling, so the zeros are clipped
sequences. Before the fix the *means* were ~2e-03; they are now ~0.9. The fix took.

**1.5B alone on MATH DEV: 63.4 % — confirmed.** From
`runs/main1/eval_base_math.jsonl` (1,000 questions, 0 % handoff, mean cost 608.5);
the same 63.4 appears in `tables/final2_main.csv` and `tables/restart_main.csv`.
GSM8K DEV 1.5B alone is 86.2 % at cost 293.2.

So **both final7 runs scored below the untrained 1.5B on MATH DEV** (60.1 and 60.3
against 63.4) while handing off nothing. The training cost about three points of
solver accuracy and bought no routing.

**What happened during training.** From `rollout_stats.json`, the model-chosen
handoff count per step out of 64 samples:

```
lambda = 0.1 :  11, 0, 0, 0, 0, 0, ... 0      (24 consecutive zero steps)
lambda = 1.0 :  11, 0, 0, 0, 0, 0, ... 0      (24 consecutive zero steps)
```

Identical in both runs — same seed, and the action is gone after the first update
regardless of lambda. Mixed groups go 4 -> 0 at the same step. The collapse guard
never fired, because it watches completion length and rollout accuracy, not the
handoff rate.

**TEST: no final7 checkpoint was ever evaluated on the held-out split.** The only
`runs/main1/test_*.jsonl` files are final4 (3 checkpoints), final6 (3 seeds),
R-immediate, final3 runA ckpt100 and final3 runD ckpt25. final7 has DEV only, and
that was the pre-registered plan.

## A2. Total GPU-hours for handoff-rl on this box

From the 152 `audit/*.runlog` files that carry a `# ... started <timestamp>`
header; each job's duration is header-start to the run log's last-write time. The
remaining 36 files in `audit/` are chain, watchdog and queue logs that drive no
GPU work of their own.

| bucket | jobs | GPU-hours |
|---|---:|---:|
| baselines, reference generations and routers | 46 | **10.09** |
| supervised warm-ups (main1 E2, final1 R-early, R-immediate) | 4 | **1.95** |
| earlier GRPO (main1 E3, plus GRPO smoke tests) | 4 | **2.04** |
| **GRPO training, final2 to final7** | 23 | **29.74** |
| evaluation (DEV + TEST evals, mixed-group diagnostic, temperature probe) | 75 | **4.25** |
| **total** | **152** | **48.06** |

Largest single entries: the 7B reference vLLM servers (5.59 h and 1.44 h, inside
the baselines bucket), then final2's three lambda runs at 3.1–3.4 h each.

Two caveats worth stating in the report:

- Every job occupied exactly one RTX A5000, and the house rule was one GPU job per
  card, so this is **card-hours**, and concurrent jobs were on different cards —
  there is no double counting. The 7B reference server did run alongside 23 other
  jobs (4.63 h of overlap), but on its own card.
- The server entries are **cards held open**, not compute: a vLLM server waiting
  for requests still occupies the GPU, so it counts here, but it is not 7 hours of
  arithmetic.

## A3. "Correct" or the right value

| claim | verdict |
|---|---|
| restart test **31.3 / 37.4 / 51.3** on **115 MATH DEV** questions | **correct** |
| best checkpoint: **all 1,511 handoffs at entry** | **correct** |
| final6 mean excess **+1.20 [-0.75, +3.15], p = 0.15** | **correct** |

Detail, so the report can cite exactly:

1. **31.3 / 37.4 / 51.3.** `tables/restart_handoff_only.csv`, row `math,e2`:
   n_handed_off = **115**, `small_alone_acc_on_handoffs` = **31.3**,
   `continue_acc_on_handoffs` = **37.39** (rounds to 37.4),
   `restart_acc_on_handoffs` = **51.3**. These are the 115 MATH DEV questions the
   E2 warm-up chose to hand off: the 1.5B gets 31.3 %, the 7B continuing the 1.5B's
   partial answer gets 37.4 %, the 7B restarting from the question gets 51.3 %.
   Restart minus continue = **+13.9** points. The 7B's average over all 1,000 MATH
   DEV questions is 81.7 %, so the router is finding questions that are hard for
   both models, not questions the 7B finds easy.

2. **1,511 handoffs, all at entry.** `runs/main1/test_final4-lam0.1-ckpt25_math.jsonl`:
   4,500 rows, **1,511** with `handoff = true`, and **1,511** of those also have
   `handoff_at_start = true`. That checkpoint — final4 lambda = 0.1 step 25 — is the
   best one by MATH TEST excess over same-rate random. Checked every TEST file:
   **every handoff in every checkpoint is at entry**; no checkpoint ever emitted the
   marker mid-solution.

3. **final6.** `runs/main1/final6_primary.json`, the pre-registered primary set
   (3 new seeds + the original final4 run): n_runs = 4, mean_excess = **1.196**,
   sd 1.226, se 0.613, ci95 = **[-0.754, +3.147]**, p = **0.14594**, values
   `[+2.198, -0.200, +0.535, +2.253]`. The interval includes zero. The three new
   seeds on their own give +0.844 [-2.208, +3.896], p = 0.356.

   Related numbers the report may want beside it: the four runs' MATH TEST handoff
   rates were **33.6 %, 26.0 %, 14.9 % and 0.0 %** at one identical setting, and the
   three final4 lambda arms gave DEV selection excesses of +2.42 / +0.58 / +2.43 and
   TEST excesses of **+2.25 / +0.10 / +1.65**. The seed effect is larger than the
   lambda effect.

---

# PART B — figures

Eight PNGs, all 300 dpi, drawn at **4.6 in wide** so they are at native size at
half a page and nothing is downscaled. One shared style module at the top of
`handoff-rl/scripts/report_figs2.py`: white surface, DejaVu Sans throughout,
recessive grid, **red `#b3121f` for the highlighted series and greys for the rest**.

**Palette check.** The data-viz validator is an ES module and this box has node
10, which cannot load it, so its computable checks were ported to Python
(`OKLab dE x100`, Machado-Oliveira-Fernandes severity-1.0 CVD simulation, WCAG
contrast) and run on the working set `#b3121f / #595959 / #8a8a8a` against a white
surface:

```
worst normal-vision dE   16.9   (floor 15)              PASS
worst CVD dE             9.8    (target 8, floor 6)     PASS
contrast vs surface      6.95 / 7.00 / 3.45 : 1         PASS
```

A **fourth** grey cannot be added without breaking one of those two floors (a
lighter step drops below 3:1 contrast and below dE 15 against its neighbour), so
`is_ratio.png` uses **one** grey for "before the fix" and separates the four runs
inside it by dash pattern, with a direct label on the highlighted line. Colour
therefore encodes before/after the fix; dash encodes which run.

| file | source |
|---|---|
| `overview.png` | diagram, no data |
| `rq1_router.png` | `main` branch, `experiments/gateway_final/artifacts/freeze-v1/final-results.json` |
| `is_ratio.png` | `audit/final{2,3,4,6,7}-*.runlog`, TRL's own per-step log lines |
| `rq3_oracle.png` | `rl-cooperation` branch, `experiments/rl_cooperation/results/full/` |
| `rq3_partner.png` | poster values — see the note below |
| `final3_curves.png` | `runs/main1/final3-run{A,B,C,D}/rollout_stats.json` |
| `final4_curves.png` | `runs/main1/final4-lam{0.1,0.3,1.0}/rollout_stats.json` |
| `final4_math_test.png` | `tables/test_main.csv`, `tables/final4_test_main.csv`, `results/scored/sr-ref{small,big}-math.jsonl` |

## B2. rq1_router.png

Three points with 95 % intervals, plus the dashed line joining 3B and 7B.
Qwen2.5-3B alone 66.7 % at 40 % of 7B cost; the question-only router 71.3 % at
70 %; Qwen2.5-7B alone 75.9 % at 100 %. Intervals resample the 5 launch blocks and
the questions within subject and level.

The honest reading, which the caption states: **the router sits on the dashed
line, it does not beat it.** The repo's own figure for this is
`primary_minus_matched_blind`: at the router's cost, its accuracy minus a blind
direct-model mixture is **+0.06 points, paired 95 % interval [-1.14, +1.43]**.

## B3. is_ratio.png

Per-step `sampling/importance_sampling_ratio/mean`, log y, dashed line at 1.0.
Mean over all logged steps:

| run | steps | mean of per-step means |
|---|---:|---:|
| final2 lambda=0.1 | 400 | 2.44e-03 |
| final3 run D | 100 | 1.89e-03 |
| final4 lambda=0.1 | 100 | 2.00e-03 |
| final6 seed 50205 | 25 | 2.47e-03 |
| **final7 lambda=0.1 (after the fix)** | 25 | **0.888** |

## B4. rq3_oracle.png

All six values were checked against the committed files. **None of them differ
from the expected values** given in the brief:

| bar | expected | actual | source |
|---|---:|---|---|
| question-based routing (E1 A1) | -0.1 | **-0.11 [-1.04, +0.85]** | `e1_exploratory.json`, `A1_minus_small_alone` |
| confidence-based handoff (E1 S3) | +1.1 | **+1.08 [+0.32, +1.86]** | `e1_exploratory.json`, `S3_minus_small_alone` |
| GRPO handoff (wave 1) | -0.7 | **-0.71 [-1.71, +0.29]** | `wave1_tests.json`, `E2.e2-v3-l0.3` |
| small-model hidden-state probe | -1.1 | **-1.13 [-1.67, -0.58]** | `probe_tests.json`, `outcome1_hidden_minus_never` |
| both-model hidden-state probes | -0.2 | **-0.25 [-0.67, +0.19]** | `partner_tests.json`, `P1_cascade_minus_never` |
| perfect allocation (oracle) | +16.8 | **+16.80** | `probe_policies.csv`, `oracle_gain_x100` at lambda 0.3 |

Three things to know about how those bars were built:

- **The GRPO bar needed its interval reconstructed.** `wave1_tests.json` stores
  `minus_never_x100` as a bare number and gives the 3-seed interval only on
  `test_reward`. Since "never handing off" is a constant, I shifted the reward
  interval by it: never = 0.497284, so -0.710 [-1.71, +0.29]. The variant is **V3**,
  the one chosen on dev for the H4 test. V2 gives -0.67, so the choice of variant
  moves the bar by 0.04 points.
- **"both-model hidden-state probes" is the 7B-cascade experiment** in
  `partner_tests.json` / `partner_policies.csv` — a probe on the *partner's* prompt
  state, not a sweep over different partner models. Easy to confuse with B5.
- **The oracle carries no interval**, because it is a deterministic upper bound
  computed from the recorded outcomes, not an estimate.

## B5. rq3_partner.png — NOT IN THE REPOSITORY

**The three-partner experiment is not in the team repository.** I searched all
nine branches for the model names (`deepseek`, `deepseek-math`, `qwen2.5-coder`,
`coder-7b`), for `similarity` / `failure similarity` / `partner model` / `whom`,
and for any partner-sweep result file. The only `deepseek` hit anywhere is a
bibliography entry in `experiments/gateway_handoff/paper.tex`. The files named
`partner_*` on the `rl-cooperation` branch are the 7B hidden-state cascade (B4
above), a different experiment.

So `rq3_partner.png` is built from the **poster values given in the brief**:
code-writing 7B **+4.8** (failure similarity 0.35), Qwen 7B **+1.6** (0.51),
DeepSeek-Math 7B **+0.5** (0.52). No intervals, because none were supplied and
none can be recomputed. The figure's own caption says this on the image, so the
provenance travels with the file. If this experiment exists, it is in someone's
local tree or a Modal workspace and should be pushed before the report cites it.

## Regenerated figures

`final3_curves.png` and `final4_curves.png` carry **"(before the IS fix)"** in
their titles, as asked. Both show runs whose gradients were weighted by the broken
importance-sampling ratio, so their *training dynamics* — not their evaluation
numbers — must be read with that caveat. `final4_math_test.png` is evaluation only
and is unaffected by the bug.

## Reproducing

```
python handoff-rl/scripts/report_figs2.py     # writes all 8 PNGs into this folder
```

It reads the team repo from a read-only clone at `/tmp/claude-1020/figs2/` (a
`git clone` of `main` plus a worktree for `rl-cooperation`). Point `REPO_MAIN` and
`REPO_COOP` at a fresh clone to re-run elsewhere.
