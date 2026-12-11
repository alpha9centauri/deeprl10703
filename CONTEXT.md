# Deep RL project — context file

Built 2026-12-04 from a read-only clone of `git@github.com:alpha9centauri/deeprl10703.git`
at `~/Desktop/deeprl_context/repo`. Every number below is copied from a file in the repo
and cited by branch, path and commit. Nothing was run, committed or pushed. Where a
requested item is not in the repo it is marked **not in repo** and listed in section H.

---

## A. Repo map

### Branches (8 remote, all fetched)

| branch | last commit | date | author | commits | authors overall |
|---|---|---|---|---|---|
| `main` | `8299fbe` | 2026-12-02 | Connor Carpenter | 59 | Connor 27, Cady 24, syh379 4 |
| `feat/gateway-checkpoint-experiment` | `8299fbe` | 2026-12-02 | Connor Carpenter | 59 | Connor 27, Cady 24, syh379 4 |
| `rl-cooperation` | `b7dd654` | 2026-12-02 | Cady He | 77 | Cady 69, Varun 4, syh379 3 |
| `fix-rollout-logprobs` | `0a802be` | 2026-12-01 | Cady He | 35 | Cady 25, Varun 5, syh379 4 |
| `handoff-rl-results` | `603fa98` | 2026-12-03 | Varun Chandra | 36 | Cady 24, Varun 7, syh379 4 |
| `merge-week2-handoff-package` | `eac6cdd` | 2026-11-16 | Cady He | 10 | Cady 6, Varun 4 |
| `week5-modal-gen` | `9fda1a9` | 2026-11-17 | Cady He | 32 | Cady 24, Varun 4, syh379 3 |
| `week5-split-protocol` | `07a2200` | 2026-11-16 | Cady He | 12 | Cady 8, Varun 4 |

`main` and `feat/gateway-checkpoint-experiment` are identical at `8299fbe`.
`syh379` appears to be a second identity for Cady He (`shuyaohe379@gmail.com`); not
stated anywhere in the repo, so treat as unconfirmed.

### Top-level folders, by branch

Shared by all branches: `data/`, `grpo_logs/`, `plots/`, `prereg/`, `results/`,
`scripts/`, `tables/`, `requirements*.txt`, `README.md`.

| branch | adds |
|---|---|
| `main`, `feat/gateway-...` | `experiments/gateway_final/`, `tests/` |
| `rl-cooperation` | `experiments/rl_cooperation/`, and 8 root docs: `HANDOFF_EXTENSIONS.md`, `HANDOFF_IS_BUG.md`, `MIDPOINT_WALKTHROUGH.md`, `NOTE_FOR_VARUN_CLAUDE.md`, `REPORT_EDITS.md`, `REPORT_EDITS_2.md`, `RL_EXPERIMENT_DESIGN.md`, `RL_RESEARCH_PROGRAM.md` |
| `handoff-rl-results`, `fix-rollout-logprobs` | `handoff-rl/` (the whole restart-mode study as a subtree) |

### Ownership

| area | owner | where |
|---|---|---|
| MATH gateway (3B→7B routing, Modal serving, billing) | Connor Carpenter | `main`, `experiments/gateway_final/` |
| rl-cooperation programme (E0–E6, probe, partner) | Cady He | `rl-cooperation`, `experiments/rl_cooperation/` |
| Restart-mode handoff study (Weeks 1–2, main1, final1–final7) | Varun Chandra | `handoff-rl-results`, `handoff-rl/` |
| The importance-sampling bug fix | Cady He | `fix-rollout-logprobs`, `0a802be` |
| Week 5 split protocol, Modal generation | Cady He | `week5-*` branches |

---

## B. Timeline

One line per phase, oldest to newest. "Verdict" is as stated in the repo.

| # | date | phase | owner | branch | verdict |
|---|---|---|---|---|---|
| 1 | 2026-11-11 → 11-16 | Week 1 baselines; Week 2 routers (confidence threshold, logistic regression); Week 2b (self-agreement, budget readout) | Varun | `merge-week2-handoff-package`, later `handoff-rl/` | routers tie same-rate random |
| 2 | 2026-11-16 → 11-17 | Week 5 split protocol; Modal generation | Cady | `week5-split-protocol`, `week5-modal-gen` | splits frozen, seed 10703 |
| 3 | 2026-11-17 → 11-18 | Self-routing baseline (prompt the model to ask) | Varun | `handoff-rl/` | 1 handoff in 7,973; 88% format non-compliance |
| 4 | 2026-11-18 | main1: E2 supervised warm-up + E3 GRPO pilot | Varun | `handoff-rl/` | learns the action, not the selection |
| 5 | 2026-11-18 | Restart test | Varun | `handoff-rl/` | **restart 51.3% vs continue 37.4%, +13.9** |
| 6 | 2026-11-24 | final1 rescue-aware labels (R-immediate, R-early) | Varun | `handoff-rl/` | best so far; CI includes zero → FAIL |
| 7 | 2026-11-24 | final2 λ sweep 0.1/0.3/1.0, 400 steps | Varun | `handoff-rl/` | 11 of 12 checkpoints FAIL; no λ effect |
| 8 | 2026-11-25 | final3 lr ×10, β on/off; truncation diagnosis | Varun | `handoff-rl/` | β=0 diverges to a one-token policy |
| 9 | 2026-11-25 | final4 clean λ sweep at cap 2048 | Varun | `handoff-rl/` | 2 of 3 λ beat random; λ itself does nothing |
| 10 | 2026-11-25 | TEST: held-out Week 5 split, Holm-corrected | Varun | `handoff-rl/` | best checkpoint **+2.25, p=0.0003** |
| 11 | 2026-11-26 | final5 `loss_type='grpo'` | Varun | `handoff-rl/` | FAIL; λ=0.1 extinguished the action in 4 steps |
| 12 | 2026-11-30 | final6 three fresh seeds | Varun | `handoff-rl/` | **headline does not replicate** |
| 13 | 2026-12-01 | E1 frozen-model decision study | Cady | `rl-cooperation` | λ controls the rate (ρ = −1.0); learned stopping beats the rule |
| 14 | 2026-12-01 | E3 restart / continue / draft | Cady | `rl-cooperation` | all three preregistered tests hold |
| 15 | 2026-12-01 | IS-bug diagnosis and fix | Cady | `fix-rollout-logprobs` `0a802be` | confirmed by Varun 12-02 |
| 16 | 2026-12-01 → 12-02 | Wave 1 deep RL: E2, E4a, E5, E6a (39 runs) | Cady | `rl-cooperation` | **E2 cannot resolve; E6 fails** |
| 17 | 2026-12-02 | Hidden-state probe | Cady | `rl-cooperation` | **verdict: stop**; no further handoff RL |
| 18 | 2026-12-02 | Partner-state cascade | Cady | `rl-cooperation` | verdict: "out of reach" |
| 19 | 2026-12-02 | Gateway frozen held-out result | Connor | `main` | **missed the 2-point target**, −4.60 pp |
| 20 | 2026-12-02 | final7 λ contrast after the fix | Varun | `handoff-rl-results` | both λ collapsed to 0% handoff |

---

## C. Methods

### C.1 Shared setup (rl-cooperation; `origin/rl-cooperation:experiments/rl_cooperation/EXPERIMENTS.md`)

| | |
|---|---|
| Agent | Qwen2.5-1.5B-Instruct, LoRA for RL |
| Partner | Qwen2.5-7B-Instruct, frozen |
| Data | Week 5 MATH splits; train 2,500 = RL prompt pool, dev 1,500 for selection, test 4,500 once. GSM8K is the control |
| Reward | `R = 1[correct] − λ · (T_small + 5·T_big) / C̄`, `C̄ = 3,101` from E1 |
| Handoff | restart (7B answers from scratch; cached lookup, no live 7B in training) |
| Evaluation | greedy decoding; decisions scored against the cached 7B |
| Statistics | the training run is the unit; ≥3 seeds, t-intervals across seeds; paired bootstrap over questions within a run; Holm within each preregistered family |

Note: `C̄ = 3,101` here vs `C_big = 2,210.64` in Varun's handoff-rl track — different
normalisers, so rewards are not comparable across the two tracks.

### C.2 Varun's restart-mode track (`origin/handoff-rl-results:handoff-rl/HANDOVER.md`, `603fa98`)

| | |
|---|---|
| Models | Qwen2.5-1.5B-Instruct (LoRA r=16, α=32, dropout=0.05, all 7 attn+MLP projections) / Qwen2.5-7B-Instruct |
| Cost rule | `cost = small_tokens × 1 + big_tokens × 5` |
| Comparator | same-rate random routing (same handoff rate, questions by coin flip) |
| Reward | `R = 1[correct] − λ · cost / C_big`, `C_big = 2,210.64` |
| Trainer | TRL 1.14.2, GRPO, `loss_type` default `dapo` unless stated; vLLM 0.19.1 colocate |
| Typical settings | lr 2e-4, β 0.04, ε 0, temperature 0.9, cap 2048, micro-batch 1, 8 prompts × 8 generations = 64/step |
| Evaluation | greedy, 2048 cap, `generation_config="vllm"`, math-verify scoring |

Per-phase settings:

| phase | λ | lr | β | loss_type | cap | steps | ckpts | seeds |
|---|---|---|---|---|---|---|---|---|
| final2 | 0.1 / 0.3 / 1.0 | 2e-5 | 0.04 | dapo | 512 | 400 | 100/200/300/400 | 1 |
| final3 A | 1.0 | 2e-4 | 0.04 | dapo | 512 | 200 | 100/200 | 1 |
| final3 B | 1.0 | 2e-4 | **0** | dapo | 512 | 200 | 100/200 | 1 |
| final3 C | 0.3 | 2e-4 | **0** | dapo | 2048 | 200 | 25…200 | 1 |
| final3 D | 0.3 | 2e-4 | 0.04 | dapo | 2048 | 100 | 25/50/75/100 | 1 |
| final4 | 0.1 / 0.3 / 1.0 | 2e-4 | 0.04 | dapo | 2048 | 100 | 25/50/75/100 | 1 each |
| final5 | 0.1 / 1.0 | 2e-4 | 0.04 | **grpo** | 2048 | 50 | 25/50 | 1 each |
| final6 | 0.1 | 2e-4 | 0.04 | dapo | 2048 | 25 | 25 | **3 (50205/50206/50207)** |
| final7 | 0.1 / 1.0 | 2e-4 | 0.04 | dapo | 2048 | 25 | 25 | 1 (50204), **after the IS fix** |

### C.3 E1, frozen-model decision (`rl-cooperation`, `c4c1adb`)

Cached environment, exact for a frozen greedy 1.5B and a restarting 7B. Handoff allowed
at the start or every 64 tokens. Seven policies: A1 supervised plug-in, A2 REINFORCE,
A3 constrained dual ascent (at-start); S1 threshold rule, S2 myopic supervised,
S3 Longstaff-Schwartz optimal stopping, S4 REINFORCE hazard (stopping). λ primary 0.3,
5 seeds, fit on train, selection on dev, test once.

### C.4 Wave 1 deep RL (`rl-cooperation`, `b7dd654`)

39 runs. Warm-ups W_R, W_S, W_0 with an epoch-1 gate. lr chosen by pilot: **2e-5**
(at 1e-4 handoffs extinguished by step 4 even at λ=0.1). 100 steps, 8 questions/step ×8,
3 checkpoints/run, dev 1,500, test 4,500 once. Variants V1/V2/V3 = credit-assignment
schemes. E6a uses dual ascent on λ with budgets B = 1,000 and 1,800.

### C.5 Gateway (`main`, `8299fbe`)

Qwen2.5-3B vs Qwen2.5-7B, question-only router, 1,400 MATH test questions × 5 fresh
launches, Modal serving, both workers capped at 2,048 tokens. Cost in "weighted output
units". Selection on 600 dev questions.

---

## D. Results

### D.1 E1, test, λ = 0.3 — `origin/rl-cooperation:experiments/rl_cooperation/results/full/E1_RESULTS.md` (`c4c1adb`)

| policy | accuracy | cost | reward | handoff | of which mid-solution |
|---|---|---|---|---|---|
| 1.5B alone | 55.7 | 616 | 0.497 | 0% | |
| 7B alone | 75.7 | 3,144 | 0.453 | 100% | |
| hindsight oracle | 78.4 | 1,222 | 0.665 | 23% | |
| A1 supervised, at start | 65.5 | 1,639 | 0.496 | 34% | 0% |
| A2 REINFORCE, at start, 5 seeds | 61.4 | 1,177 | 0.500 | 24% | 0% |
| S1 threshold rule | 72.4 | 2,462 | 0.486 | 63% | 46% |
| S2 myopic supervised | 73.3 | 2,498 | 0.491 | 61% | 45% |
| **S3 optimal stopping** | **63.2** | **1,286** | **0.508** | **21%** | **92%** |
| S4 REINFORCE stopping, 5 seeds | 64.5 | 1,649 | 0.486 | 32% | 100% |

| test | result | verdict |
|---|---|---|
| H1 λ controls the handoff rate | Spearman ρ = −1.0 every seed; pooled −0.989, p ≈ 10⁻²⁴ | **holds** |
| H2 best stopping (S3) vs best at-start (A2, dev-chosen) | +0.76 reward×100 [−0.16, +1.68], Holm p = 0.10 | not resolved |
| H3 learned stopping (S3) vs threshold (S1) | +2.17 [+1.13, +3.25], Holm p = 0.0004 | **holds** |

Exploratory, test reward ×100 at λ=0.3: S3 +1.08 [+0.32, +1.86]; A1 −0.11 [−1.04, +0.85];
S3 − A1 +1.19 [+0.16, +2.22].

### D.2 E3, restart vs continue vs draft — `.../E3_RESULTS.md` (`ce72fdd`)

MATH dev, 3,476 prefixes from 1,499 questions, cuts at 128/256/512 tokens.

| test | result | Holm p | predicted |
|---|---|---|---|
| H3.1 1.5B wrong: restart − continue, accuracy | **+18.8** pts [+15.2, +22.4] | < 0.0001 | +12 |
| H3.2 1.5B right: continue's 7B-token saving vs restart | **44%** [43%, 46%] | < 0.0001 | 45% |
| H3.3 1.5B wrong: draft − continue, accuracy | **+5.2** pts [+2.8, +7.5] | < 0.0001 | +8 |

| | cut | restart | continue | draft | prefixes |
|---|---|---|---|---|---|
| 1.5B wrong | 128 | 56.4 | 46.3 | 50.1 | 553 |
| | 256 | 56.3 | 35.0 | 40.8 | 554 |
| | 512 | 53.4 | 25.8 | 32.0 | 388 |
| 1.5B right | 128 | 97.5 | 98.4 | 97.5 | 922 |
| | 256 | 97.0 | 97.6 | 97.9 | 804 |
| | 512 | 94.5 | 94.1 | 94.9 | 255 |

### D.3 Wave 1 deep RL on test — `.../DEEP_LOG.md` (`b7dd654`), tests in `wave1_tests.json`

| test | result | predicted | |
|---|---|---|---|
| H2.1–H2.3, handoff rate higher at λ 0.1 than 1.0 | 0.0% at both λ in all 18 runs, swing 0 | swings of 20, 40, 55 pts | **not resolved** |
| V3 regret against A1, λ 0.3 | +0.60 | +0.5 (−1 to +2) | as predicted |
| H4, E4a (V3) − E2's V3, λ 0.3 | +0.47 [−0.78, +1.72]; paired bootstrap [−0.30, +1.24] | +0.8 | as predicted |
| H5.L1–L5, joint (V2) − solver-only, solo accuracy | −1.5, −1.5, −0.9, +0.1, +0.7; Holm p ≥ 0.40 | none resolved | as predicted |
| **H6, E6a test cost within 15% of B** | **0 of 6**: cost 593–648 vs 1,000; 615 vs 1,800 | holds | **fails** |
| E6a final λ | 0 in 5 of 6 runs, 0.02 in one | 0.45 / 0.25 | outside both ranges |

By arm, test, at each arm's λ:

| | λ 0.1 | λ 0.3 | λ 1.0 |
|---|---|---|---|
| E2 − never asking (V1/V2/V3) | −1.0 / −1.0 / −0.4 | — / −0.7 / −0.7 | +0.7 / +0.1 / −1.0 |
| E2 regret against A1 | 12.4 / 12.3 / 11.8 | — / 0.6 / 0.6 | −0.7 / −0.1 / +1.0 |
| E2 regret against hindsight oracle | about 21.5 | about 17.5 | 5.3 to 7.1 |

Dev, means across seeds at each run's dev-selected checkpoint:

| | handoff on dev, greedy | solo accuracy | dev reward at the arm's λ | E1 on dev, same λ |
|---|---|---|---|---|
| W_R, the start | 2.9% | 60.7, marker blocked | | |
| E2 λ 0.1 V1/V2/V3 | 0 / 0 / 0 | 62.6 / 62.0 / 61.4 | 0.608 / 0.601 / 0.595 | 1.5B alone 0.601; **A1 0.718** |
| E2 λ 1.0 V1/V2/V3 | 0 / 0 / 0 | 62.7 / 62.3 / 61.0 | 0.449 / 0.439 / 0.431 | 1.5B alone 0.425 |
| E4a V2/V3 | 0 / 0.2% | 62.6 / 63.3 | 0.570 / 0.576 | 1.5B alone 0.562 |
| E5 solver-only | blocked | 63.4 | 0.581 | |
| E6a B 1,000 / 1,800 | 0.4% / 0% | 62.6 / 61.8 | | cost 607 / 603 vs B |

RL-trained solo accuracy 53.0–55.2 on test against the base model's 55.7.

### D.4 Probe — `.../PROBE_RESULTS.md` (`b7dd654`)

| outcome, test, λ = 0.3 | result | predicted |
|---|---|---|
| 1. Best hidden-state policy − never asking, reward ×100 | **−1.13** [−1.67, −0.58] | +2.5 |
| 2. Hidden-state policy − logprob policy of the same kind | **−0.93** [−1.48, −0.38] | +1.0 |
| Secondary: gain policy (also predicts the 7B) − never asking | +0.51 [−0.03, +1.05] | |
| **Hindsight oracle − never asking** | **+16.80** | |

Test AUROC for predicting whether the 1.5B's own answer is right:

| point in the answer | hidden state | E1's logprob features |
|---|---|---|
| t = 0, before writing anything | **0.842** | 0.839 |
| 64 tokens | 0.753 | 0.629 |
| 128 | 0.766 | 0.684 |
| 256 | 0.769 | 0.729 |
| 512 | 0.711 | 0.713 |
| end of the answer | **0.886** | 0.863 |

Rescuability AUROC: **0.645 from the question**, 0.722 at the end.

By fifth of predicted 1.5B correctness — `probe_diagnosis.csv`, two blocks:

`point = 0` (question only, n = 900 per fifth):

| fifth | p_small | 1.5B right | 7B right | rescuable |
|---|---|---|---|---|
| 1 | 0.1723 | **14.67%** | 36.67% | **26.00%** |
| 2 | 0.4414 | 33.22% | 65.67% | 36.44% |
| 3 | 0.6906 | 57.78% | 84.44% | 30.11% |
| 4 | 0.8637 | 78.78% | 93.44% | 16.11% |
| 5 | 0.9608 | 94.00% | 98.22% | 4.67% |

`point = end` (end of answer, the table printed in PROBE_RESULTS.md):

| fifth | predicted | 1.5B right | 7B right | rescuable |
|---|---|---|---|---|
| 1 | 0.12 | 7.8% | 41.3% | 35.8% |
| 2 | 0.42 | 31.1% | 63.2% | 36.6% |
| 3 | 0.69 | 59.7% | 81.1% | 25.7% |
| 4 | 0.86 | 83.7% | 94.2% | 12.2% |
| 5 | 0.95 | 96.2% | 98.6% | 3.1% |

### D.5 Partner-state cascade — `partner_tests.json`, `partner_auroc.csv`

| | |
|---|---|
| 7B state layer / C | L21 / 0.001 |
| dev AUROC, 7B prompt state → 7B correct | 0.8756 |
| test AUROC, 7B correct | 0.8520 |
| test AUROC, rescuable | 0.6491 |
| test AUROC, rescuable from cascade score | 0.7006 |
| P1 cascade − never | −0.2452 [−0.6690, +0.1901], p = 0.2674 |
| P2 cascade − 1.5B-only gain | −0.7526 [−1.3173, −0.1987], p = 0.0094 |
| free-consult − never | +1.0013 [+0.2843, +1.7135], p = 0.006 |
| **verdict** | **out of reach** |

### D.6 Gateway held-out — `origin/main:experiments/gateway_final/RESULTS.md` (`8299fbe`)

| Held-out policy | Accuracy (95% interval, %) | Mean weighted units (95% interval) |
|---|---:|---:|
| Question-only gateway | 71.30% (69.26 to 73.30) | 2,169.3 (2,098.1 to 2,243.3) |
| Direct 7B | 75.90% (73.96 to 77.76) | 3,116.8 (3,053.6 to 3,187.1) |
| Direct 3B | 66.74% (64.59 to 68.80) | 1,256.9 (1,226.0 to 1,289.8) |

| Block | Gateway acc | Direct 7B acc | Gap (pts) | Gateway cost / 7B | A10 GPU-s | L40S GPU-s | Modal cost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 71.50% | 76.57% | −5.07 | 69.70% | 2,741 | 2,988 | $2.709 |
| 1 | 71.43% | 76.14% | −4.71 | 69.17% | 2,614 | 2,928 | $2.629 |
| 2 | 70.50% | 75.79% | −5.29 | 69.84% | 2,690 | 2,918 | $2.650 |
| 3 | 72.07% | 75.29% | −3.21 | 69.64% | 2,696 | 2,921 | $2.653 |
| 4 | 71.00% | 75.71% | −4.71 | 69.66% | 2,884 | 2,964 | $2.745 |

Cross-project contrasts — `experiments/gateway_final/comparison/README.md`:

| Difference | Sample and reference | Estimate [95% interval] |
|---|---|---:|
| Frozen gateway − direct 7B | 1,400 test questions × 5 launches | −4.60 [−6.03, −3.06] pp |
| Frozen gateway − random assignment | Same questions and launches, matched mean cost | +0.06 [−1.14, +1.43] pp |
| 7B gain on sent − retained questions | Same questions and launches, paired direct workers | +0.83 [−2.99, +4.82] pp |
| E1 optimal stopping − fixed threshold | 4,500 test, λ=0.3 | +2.17 [+1.13, +3.25] reward×100 |
| E1 optimal stopping − best at-start policy | Same bank, comparator selected on dev | +0.76 [−0.16, +1.68] reward×100 |
| DAPO − random handoff | 4,500 test, same handoff frequency, one checkpoint | +2.25 [+1.20, +3.27] pp |
| DAPO − supervised router | Same checkpoint and questions, matched mean cost | +0.53 [−0.67, +1.71] pp |
| DAPO − random handoff | Same handoff frequency, mean across four training runs | +1.20 [−0.75, +3.15] pp |

Modal: **$16.87 project resource usage, $0.00 billed**; 17,217 A10 GPU-seconds and
18,478 L40S GPU-seconds; cap $50. (`artifacts/billing/final-settlement-0.json`,
`project_resource_cost_observed_usd: 16.87477788`.)

### D.7 Varun's restart-mode track — `origin/handoff-rl-results:handoff-rl/`

Restart test, 115 MATH DEV handed-off questions (`tables/restart_handoff_only.csv`):

| | accuracy |
|---|---|
| 1.5B alone on those questions | 31.3% |
| 7B continuing the prefix | 37.4% |
| 7B restarting | **51.3%** |
| restart − continue | **+13.91** |
| 7B on an average MATH DEV question | 81.7% |

MATH TEST (4,500), `tables/test_main.csv` and `tables/final4_test_main.csv`:

| system | handoff | accuracy | mean cost |
|---|---:|---:|---:|
| 1.5B alone | 0% | 55.13 | 619.1 |
| R-immediate | 11.82% | 58.04 | 1,040.7 |
| final3 runA ckpt-100 | 29.36% | 62.67 | 1,576.9 |
| final3 runD ckpt-25 | 27.56% | 62.31 | 1,601.5 |
| final4 λ=0.1 ckpt-25 | 33.58% | 64.29 | 1,771.6 |
| final4 λ=0.3 ckpt-50 | 6.93% | 56.67 | 879.5 |
| final4 λ=1.0 ckpt-25 | 31.62% | 63.29 | 1,706.7 |
| Router 2 @29.4% (DEV-fitted) | 29.36% | 64.87 | 1,921.0 |
| 7B alone | 100% | 75.69 | 3,133.8 |

final4 primary, Holm across three (`tables/final4_test_primary.csv`):

| λ | Δ accuracy vs same-rate random | 95% CI | p raw | p Holm | significant |
|---|---:|---|---:|---:|---|
| 0.1 | **+2.25** | [1.20, 3.27] | 0.0001 | **0.0003** | yes |
| 0.3 | +0.10 | [−1.07, 1.26] | 0.8632 | 0.8632 | no |
| 1.0 | **+1.65** | [0.58, 2.74] | 0.0032 | **0.0064** | yes |

final6 seed replication (`tables/final6_seeds.csv`, `runs/main1/final6_primary.json`):

| seed | handoff | accuracy | excess over same-rate random |
|---|---:|---:|---:|
| 50205 | 25.96% | 62.67 | **+2.20** |
| 50206 | **0.00%** | **54.93** | **−0.20** |
| 50207 | 14.91% | 58.73 | +0.54 |
| 50204 (original) | 33.58% | 64.29 | +2.25 |

| set | mean | sd | 95% CI across runs | excludes zero |
|---|---:|---:|---|---|
| 3 new seeds + original | **+1.20** | 1.23 | **[−0.75, +3.15]** | **no** (p = 0.146) |
| 3 new seeds only | +0.84 | 1.23 | [−2.21, +3.90] | no (p = 0.356) |

GSM8K TEST (3,473); 1.5B alone 85.83, 7B alone 95.08:

| checkpoint | handoff | accuracy | random | excess |
|---|---:|---:|---:|---:|
| R-immediate | 2.39% | 85.95 | 86.05 | −0.11 |
| final3 runA ckpt-100 | 14.22% | 88.40 | 87.15 | **+1.25** |
| final3 runD ckpt-25 | 0.03% | 85.11 | 85.84 | −0.72 |
| final4 λ=0.1 ckpt-25 | 1.27% | 85.83 | 85.95 | −0.12 |
| final4 λ=0.3 ckpt-50 | 0.92% | 84.91 | 85.92 | −1.01 |
| final4 λ=1.0 ckpt-25 | 2.02% | 86.01 | 86.02 | −0.01 |

---

## E. The importance-sampling bug

### What it was

`origin/rl-cooperation:NOTE_FOR_VARUN_CLAUDE.md` and `HANDOFF_IS_BUG.md`, and
`origin/handoff-rl-results:handoff-rl/HANDOVER.md` §5.

The custom rollout in `final3_grpo.py` (which ran final3–final6) and identically in
`final2_grpo.py` passed no `logprobs=` to vLLM's `SamplingParams`, so `c.logprobs` was
`None` and the fallback `[0.0] * len(ids)` fired (`final3_grpo.py:210`,
`final2_grpo.py:75`). The re-appended `<HANDOFF>` marker was hard-coded to 0.0
(`final3_grpo.py:226`, `final2_grpo.py:91`).

TRL 1.14.2 defaults, not overridden anywhere in the repo:
`vllm_importance_sampling_correction=True`, `mode="sequence_mask"`, `clip_max=3.0`.
`grpo_trainer.py:2724–2736` computes `ratio = exp(sum(policy_logprob − sampling_logprob))`
and `:3218` multiplies that completion's policy-gradient loss by it. With the sampling
side at zero the ratio is the completion's own probability: **about 1e-39 for a 600-token
self-answer and about 0.13 for a four-token at-start handoff.** Self-answers contributed
almost no policy gradient; the handoff marker carried nearly all of it. The KL term is
added afterwards (`:3221`) and was unaffected.

This is the **reverse** of the earlier report's §2.4 account, which said the decision got
0.39% of the gradient — that figure was computed from token counts alone
(`first_token_share_*`, `final3_grpo.py:289–290`).

### Evidence from the logs

TRL records `sampling/importance_sampling_ratio`; on-policy it should read about 1.0.
From `HANDOVER.md` §5:

| run | mean | min |
|---|---:|---:|
| final2, final3, final4, final6 | ~0.002 | 0.0 |
| **final7 (after the fix)** | **0.90** | 0.28 |

Cady's smoke test independently reports 0.90–0.96 (`DEEP_LOG.md`), and Wave 1 reports
mean 0.88–0.91 in every run.

### The fix

Commit **`0a802be`**, Cady He, 2026-12-01, branch `fix-rollout-logprobs`, titled
"Give TRL the real sampling logprobs in the restart-mode rollout". Three changes in each
of `final2_grpo.py` and `final3_grpo.py`, plus a 138-line test:

1. `SamplingParams(..., logprobs=0)`.
2. Re-appended marker tokens get `float("nan")`, which TRL maps to a ratio of exactly 1.
3. Forced handoffs keep a logprob only while the retokenized cut text agrees with what
   vLLM sampled.

The silent `[0.0] * len(ids)` fallback is removed. `handoff-rl/tests/test_rollout_logprobs.py`
runs the real `rollout()` from both scripts against a fake vLLM and asserts every ratio is
1; it fails on the parent commit (`0.0 != -0.15` per the note; `0.0 != -0.2` per HANDOVER).

Merged into `handoff-rl-results` at **`0d29a64`** (2026-12-02).

### Which runs were affected

**Affected** (per `HANDOVER.md` §5): `main1_e3.py` — *still unfixed* — plus
`final2_grpo.py` and `final3_grpo.py`, so main1 E3, final2, final3, final4, final5,
final6.

**Not affected**: Week 1 baselines, Week 2/2b routers, self-routing, the restart test,
the supervised warm-ups, and every evaluation script, none of which use that rollout.
Cady's note adds that test-set evaluation is separate generation and scoring, so reported
checkpoint results remain correct measurements; what changes is the account of training
dynamics.

### Every run made after the fix

| run | owner | date | configuration | result |
|---|---|---|---|---|
| Engineering smoke test | Cady | 2026-12-01 | 3 steps each, lr 1e-4, λ=0.3, seed 0, all code paths | IS ratio 0.90–0.96. **Handoff rate fell 9.4% → 0% after one step** in all three handoff-capable configs → Amendment 1 (`689338a`) |
| lr pilot, V1 seed 0, 25 steps | Cady | 2026-12-01 | lr 1e-4 λ0.3 / 1e-4 λ0.1 / 2e-5 λ0.3 / 2e-5 λ0.1 | 1e-4 extinguished at both λ by step 4; 2e-5 alive (mean 4.2% and 5.7%). **Decision: lr 2e-5** |
| Wave 1, 39 runs (E2 ×24, E4a, E5, E6a) | Cady | 2026-12-01→02 | lr 2e-5, 100 steps, 3 seeds | All exit 0; IS ratio 0.88–0.91. **Greedy dev handoff 0.0% at every checkpoint of every E2 run.** H2.1–H2.3 not resolved; H6 fails 0 of 6; H4, H5 as predicted |
| final7 λ=0.1 | Varun | 2026-12-01 | lr 2e-4, β 0.04, dapo, cap 2048, 25 steps, seed 50204 | IS ratio mean 0.898 at step 0. MATH DEV **0.0% handoff, 60.10 accuracy, cost 562.1** |
| final7 λ=1.0 | Varun | 2026-12-01 | as above, λ=1.0 | MATH DEV **0.0% handoff, 60.30 accuracy, cost 551.5** |

final7 GSM8K DEV: λ=0.1 → 0.0% handoff, 86.40, cost 234.1; λ=1.0 → 0.0% handoff, 87.40,
cost 272.3. (`handoff-rl/tables/final5_dev.csv` holds final5; final7 rows are in
`runs/main1/eval_final7-*`; the PREREG is `handoff-rl/PREREG_final7.md`.)

Both final7 runs score **below 1.5B alone on MATH DEV (63.40)**. Note the deviation from
Cady's suggestion in `NOTE_FOR_VARUN_CLAUDE.md` §5, which proposed 8 runs
(λ ∈ {0.1, 1.0} × loss_type ∈ {dapo, grpo} × 2 seeds, 50 steps); what ran was 2 runs,
dapo only, 1 seed, 25 steps.

---

## F. Poster claims, checked against the repo

| claim | found? | source | split / n | runs | exact numbers |
|---|---|---|---|---|---|
| **Question-text router, 3B vs 7B, 30% compute saved, −4.6 points, +0.06 over random** | **yes** | `origin/main:experiments/gateway_final/RESULTS.md` and `comparison/README.md` (`8299fbe`) | 1,400 MATH test questions | 5 fresh launches | gateway − direct 7B = **−4.60 pp** [−6.03, −3.06]; cost **69.60%** of direct 7B [67.60, 71.52] → **30.40% saved**; gateway − blind direct-model mixture at matched cost = **+0.06 pp** [−1.14, +1.43]. Accuracies: gateway 71.30%, 7B 75.90%, 3B 66.74% |
| **"All 24 fixed-cost GRPO runs stop handing off"** | **yes** | `origin/rl-cooperation:.../DEEP_LOG.md` (`b7dd654`) | MATH dev 1,500, greedy | 24 E2 runs (3 variants × 3 λ × 3 seeds, minus one cell) | "The greedy dev handoff rate is **0.0% at every checkpoint of every E2 run**: all 24 runs, all three variants, at λ = 0.1, 0.3 and 1.0." On test: "0.0% at both λ in all 18 runs … swing 0". Warm start W_R hands off on 2.9% of dev |
| **"No budget-constrained run meets its target"** | **yes** | same file, H6 row | MATH test 4,500 | 6 E6a runs (B 1,000 and 1,800 × 3 seeds) | "H6, E6a test cost within 15% of B: **0 of 6**: cost 593 to 648 against 1,000 and 615 against 1,800". Final λ = 0 in 5 of 6 runs, 0.02 in one |
| **Perfect allocation +16.8 reward points** | **yes** | `origin/rl-cooperation:.../PROBE_RESULTS.md` (`b7dd654`) | MATH test, λ = 0.3 | n/a (oracle) | "Hindsight oracle minus never asking **+16.80**" (reward × 100). Consistent with E1's oracle reward 0.665 vs 1.5B alone 0.497 |
| **Hidden-state probes AUROC 0.84 vs 0.65** | **yes** | same file; `probe_auroc.csv`, `probe_tests.json` | MATH test | 1 probe fit | 1.5B hidden state at **t = 0 → 0.842** AUROC for its own correctness (logprob features 0.839; end of answer 0.886). **Rescuability 0.645 from the question**, 0.722 at the end. Related: 7B prompt state → 7B correct, test 0.8520 (`partner_tests.json`) |
| **Hardest-fifth: 85% wrong, 26% rescued, 59% both wrong** | **yes, with a caveat** | `origin/rl-cooperation:.../probe_diagnosis.csv`, rows with `point = 0` | MATH test, n = 900 in fifth 1 | 1 probe fit | fifth 1, question-only probe: 1.5B right **14.67%** → **85.33% wrong**; rescuable **26.00%**; both wrong = 1 − 0.1467 − 0.2600 = **59.33%**. **Caveat:** the table printed in `PROBE_RESULTS.md` is the `point = end` block, where fifth 1 reads 7.8% right / 35.8% rescuable / 58.7% 7B-wrong. The poster numbers come from the `point = 0` block in the CSV, not from the markdown table |
| **Three partners: code-writing 7B +4.8, Qwen 7B +1.6, DeepSeek-Math 7B +0.5, with failure similarity** | **NO — not in repo** | — | — | — | No branch mentions DeepSeek, a code-writing/coder model, Mathstral, Llama or Mistral in any `.md`, `.py`, `.json` or `.csv`. The `partner_*` files are a **different** experiment: the 7B's own prompt hidden state used for a cascade (§D.5). The only "+4.8" in the repo is "live-minus-replayed weighted cost averaged **+4.8 units** per question" in the gateway replay check (`RESULTS.md:46`), an unrelated quantity. "+1.6" and "+0.5" with these meanings do not appear |

---

## G. Open items

**Planned but not run**

- `EXPERIMENTS.md` status table lists **E2 "next, by Dec 8"**, **E3 "by Dec 8"**,
  **E4 core by Dec 8 with restart-or-continue as stretch**, **E5 by Dec 8**, **E6 core by
  Dec 8 with budget-conditioned as stretch**. Wave 1 has since run E2/E4a/E5/E6a; a
  **Wave 2** is referenced ("Wave 2's orchestrator must skip any run whose
  `train_summary.json` already exists") but no Wave 2 results are in the repo.
- **E4b (restart or continue, learned by RL)** — E3 concludes it "is less likely than E4a
  to find something new … a reason to keep it as the stretch it already is".
- `HANDOFF_EXTENSIONS.md` proposes **Experiment A, a question-only probe** on Varun's
  4,500 MATH test questions, and an optional **`|o_i|^p` normalizer sweep** turning
  gradient share into a continuous axis. The probe appears to have been run as
  `PROBE_RESULTS.md`; the normalizer sweep is not in the repo.
- `HANDOFF_EXTENSIONS.md` §3 lists **three free reanalyses** needing Varun's per-question
  outputs, including a routing ceiling at the policy's own 33.6% rate. Those outputs were
  pushed on 2026-12-02 (`0d29a64`); no reanalysis output is in the repo.
- `main1_e3.py` **still carries the IS bug** (stated in `HANDOVER.md` §5); fixing it is
  listed as an open item there.
- `HANDOVER.md` §8 lists: seeds (3+ per setting) always; understanding the handoff
  action's instability; and a question-only predictability ceiling.

**Contradicted by a later result**

| earlier claim | contradicted by |
|---|---|
| "λ has no effect on the decision" (final2/final4) | E1: with the model frozen, λ controls the rate perfectly, ρ = −1.0 in every seed. `EXPERIMENTS.md` E0 marks this **"false as a property of the reward"**, open for GRPO |
| "The decision gets about 0.4% of the gradient" (final4 loss check) | **"invalid as measured"** per `EXPERIMENTS.md` E0; the IS bug means short completions dominated instead |
| "The GRPO headline +2.25 over random" | final6: 4-run mean +1.20 [−0.75, +3.15] → **"does not replicate"** |
| final3 NOTE: "the 2048 cap leaves 33% of self-answers truncated" | `HANDOVER.md` §5: a derivation error; direct instrumentation measures **1.3–1.6%** |
| final5's reading that `loss_type` was the blocker | final7: with correct IS ratios both λ collapse to 0% handoff anyway |
| "Continuing inherits the small model's errors" | marked **"not yet re-measured → E3"** in E0; E3 then confirmed it (+18.8 pts) |

**Unresolved / flagged**

- `DEEP_LOG.md`: Modal ran the Wave 1 orchestrator twice; 28 duplicates cancelled, 11
  allowed to finish, **about 13 A100-hours spent on duplicates**. Seed 0 of those 11 runs
  is the rerun.
- `RESULTS.md`: the checkpoint finalist's cost "fell outside the frozen question-only
  bracket on the test audit. That comparison cannot establish an equal-cost advantage for
  either system."
- `RESULTS.md`: weighted-output savings did not translate into faster serving — gateway
  56.9 s vs direct 7B 44.6 s of warm generation per launch.
- `NOTE_FOR_VARUN_CLAUDE.md` asks for the `vllm_ids_end_with_marker` field value from the
  first fixed run to be reported back; no record of that value is in the repo.
- `EXPERIMENTS.md` E0 lists one outstanding item: "confirm the importance-sampling bug in
  W&B". `HANDOVER.md` reports the confirmation from local logs, not W&B.

---

## H. Not found

Items requested that are **not in the repo**:

1. **The three-partner experiment in section F** — "code-writing 7B +4.8, Qwen 7B +1.6,
   DeepSeek-Math 7B +0.5, with failure similarity". No alternative partner model
   (DeepSeek, a coder model, Mathstral, Llama, Mistral) is named anywhere on any branch,
   and no table carries that set of three gains. The `partner_*` files are the 7B
   hidden-state cascade (§D.5), a different experiment. The repo's only "+4.8" is the
   gateway's live-vs-replay cost difference.

Partial / qualified:

2. **Hardest-fifth 85 / 26 / 59** is in the repo but **only in `probe_diagnosis.csv`
   (`point = 0`)**, not in any prose file; the markdown table in `PROBE_RESULTS.md` shows
   the `point = end` block with different numbers (7.8 / 35.8 / 58.7). The poster should
   cite the CSV and say "question-only probe".
3. **final7's per-question DEV outputs and tables** are in the repo under
   `runs/main1/eval_final7-*`, but there is **no `NOTE.md` or results markdown for
   final7**; the numbers in §E come from the eval JSONL and the chain log.
4. **Wave 2 results** — referenced in `DEEP_LOG.md` but absent.
5. **The W&B confirmation of the IS bug** requested in `NOTE_FOR_VARUN_CLAUDE.md` part 1,
   and the `vllm_ids_end_with_marker` value requested in part 4 — neither is recorded in
   the repo.
6. **The final report PDF** (`10_703_Final_Project_Report__Just_Handoff_ (1).pdf`) is
   referenced by `HANDOFF_EXTENSIONS.md` but is not committed.
