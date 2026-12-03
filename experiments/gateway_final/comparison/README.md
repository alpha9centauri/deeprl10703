# When does model routing buy accuracy?

**The question-only gateway saved 30.40% of weighted output cost and lost 4.60 percentage points of accuracy relative to direct 7B.** It met the registered cost target and missed the two-point accuracy margin. At the same mean cost, allocating questions randomly between the same two workers gave almost identical accuracy. [Research note (PDF)](paper.pdf) · [Frozen experiment results](../RESULTS.md)

## Did the gateway send 7B the right questions?

<img src="routing-gain.png" width="455" alt="The 7B accuracy advantage was larger on questions selected for 7B in development. On test it was about nine points in both groups.">

**Figure 1.** Direct 7B minus direct 3B accuracy on questions the frozen policy assigned to each worker. Both direct workers answered every question. The bottom row subtracts the gain on questions kept on 3B from the gain on questions sent to 7B. Bars show paired 95% intervals. [Vector figure](routing-gain.pdf)

On development, direct 7B gained 9.90 points on questions sent to it and 3.37 on questions kept on 3B. On test, those gains were 9.59 and 8.76 points. The router found questions on which 7B helped, but it left questions with a similar average gain on 3B. The development estimate uses the same 600 questions that selected the policy.

## Comparisons across the project

**Table 1.** Selected within-study contrasts on MATH. Accuracy differences use percentage points (pp). Reward differences use $100R_\lambda$, where $R_\lambda$ subtracts a token-cost penalty from correctness. Intervals are 95%. The five gateway launches repeat the same questions. The four DAPO runs repeat training.

| Difference | Sample and reference | Estimate [95% interval] |
| --- | --- | ---: |
| Frozen gateway − direct 7B | 1,400 test questions × 5 launches | −4.60 [−6.03, −3.06] pp |
| Frozen gateway − random assignment | Same questions and launches, matched mean cost | +0.06 [−1.14, +1.43] pp |
| 7B gain on sent − retained questions | Same questions and launches, paired direct workers | +0.83 [−2.99, +4.82] pp |
| E1 optimal stopping − fixed threshold | 4,500 test questions, $\lambda=0.3$ | +2.17 [+1.13, +3.25] reward × 100 |
| E1 optimal stopping − best at-start policy | Same bank, comparator selected on development | +0.76 [−0.16, +1.68] reward × 100 |
| DAPO − random handoff | 4,500 test questions, same handoff frequency, one checkpoint | +2.25 [+1.20, +3.27] pp |
| DAPO − supervised router | Same checkpoint and questions, matched mean cost | +0.53 [−0.67, +1.71] pp |
| DAPO − random handoff | Same handoff frequency, mean across four training runs | +1.20 [−0.75, +3.15] pp |

- **Budget design changed the ranking.** A hard cap of 2,048 weighted units allowed only 409 direct 7B tokens. It stopped 64 of 100 MATH development answers at the budget. Direct 3B scored 72% and 7B scored 45%. In the final gateway protocol, both workers could emit up to 2,048 tokens, and direct 7B led 3B on test, 75.90% to 66.74%. The samples and budget rules differ. [Budget and accuracy figure](budget-and-frontier.pdf)
- **Restarting and continuing used the prefix differently.** On the 92 development questions eligible in both protocols, restart minus continuation was +8.70 pp [+1.09, +16.30] after a 1.5B prefix and +3.26 pp [−4.35, +10.87] after a 3B prefix. The paired difference between these effects was −5.43 pp [−15.22, +4.35]. Prefix author, token allowance, cut rule and restart generation differed across protocols. [Prefix transfer figure](prefix-transfer.pdf) · [Question-level outcomes](matched-prefixes.csv)
- **Earlier gains depended on the information and control.** A supervised router that paid for a complete 1.5B answer exceeded its blind reference by 3.22 pp on GSM8K and 4.35 pp on MATH-500 at exploratory operating points. E1 learned when to abandon a partial attempt. Its reward gain over a threshold was clear, while its interval against the best at-start rule included zero. The original DAPO checkpoint spent an extra 100.2 weighted units per question compared with same-frequency random handoff. [Learned policies and controls](learning-and-controls.pdf)
- **Weighted output savings did not translate into faster serving here.** On the matched 32-question workload, the gateway averaged 56.9 seconds of summed warm generation time per launch versus 44.6 seconds for direct 7B. All five launches missed the accuracy margin. The supplementary figure shows the development candidates and each launch alongside the pooled estimate. [Selection and replication](selection-and-replication.pdf) · [Timing and replay](../RESULTS.md)

## Data and uncertainty

The gateway cost is $C=2T_3+5T_7$, including prefix tokens. The experiment compared the router to a question-independent mixture at the router's observed mean cost. Its weighted cost ratio was 69.60% [67.60%, 71.52%]. The confirmatory intervals jointly resampled whole launches and shared questions stratified by subject and difficulty. The post hoc allocation analysis used the same design with 2,000 draws. Five launches give limited precision about run-to-run variation.

For the shared-prefix analysis, each bootstrap draw sampled 92 question IDs with replacement and retained both methods and both protocols for each ID. The reported difference subtracts the 1.5B-prefix effect from the 3B-prefix effect in each draw. These exploratory intervals are pointwise. The DAPO across-run interval uses Student's $t$ with three degrees of freedom. The original run used a different prompt-draw horizon from the three fresh seeds, whose mean gain was +0.84 pp [−2.21, +3.90]. [Machine-readable estimates and source hashes](results.json) · [Rollout audit](https://github.com/alpha9centauri/deeprl10703/blob/b7dd654fd4b1b6f52b189d3e42f3c640411aee16/HANDOFF_IS_BUG.md)

## Reproduction

Run the following from the repository root. The analysis uses Python 3.11, the pinned local dependencies and saved generations. A full clone with the following branches contains the archived inputs. [Gateway archive](https://github.com/alpha9centauri/deeprl10703/tree/1adec5e2c1d52638d23286bf879432686cd7aea6/experiments/gateway_final) · [RL cooperation archive](https://github.com/alpha9centauri/deeprl10703/tree/b7dd654fd4b1b6f52b189d3e42f3c640411aee16/experiments/rl_cooperation/results/full) · [Restart-training archive](https://github.com/alpha9centauri/deeprl10703/tree/51899fa88acc2750c360107f577428d4990ae9f9/handoff-rl/tables)

```sh
git fetch origin rl-cooperation handoff-rl-results
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r experiments/gateway_final/local-requirements.lock
study=experiments/gateway_final/comparison
.venv/bin/python "$study/analyze.py"
.venv/bin/python "$study/figures.py"
```

Build the manuscript with TeX Live, `latexmk` and the official ICML 2026 preprint style. Run the block from the repository root. [ICML author instructions](https://icml.cc/Conferences/2026/AuthorInstructions) · [Manuscript source](paper.tex)

```sh
study=experiments/gateway_final/comparison
build_dir=$(mktemp -d)
curl -fsSL https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip -o "$build_dir/style.zip"
echo "8b29290f5828e176debb57ea9cc00252502973d55ea561a2f18a7f0a326bfc6c  $build_dir/style.zip" | sha256sum -c -
unzip -q "$build_dir/style.zip" icml2026.sty -d "$build_dir"
(cd "$study" && TEXINPUTS="$build_dir:" SOURCE_DATE_EPOCH=1796256000 latexmk -pdf -halt-on-error -outdir="$build_dir" paper.tex)
cp "$build_dir/paper.pdf" "$study/paper.pdf"
```
