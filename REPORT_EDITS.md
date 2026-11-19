# What to change in the midpoint report

Written against the PDF at `10_703_mid_point_report_template.pdf` (10 pages, as compiled
on 2026-11-18). Everything here comes from a committed table in `tables/`, and every
number is cited with the file it comes from so you can check it without rerunning
anything.

The headline: **Section 2.6 is a one-line placeholder, and it is the home of roughly
half the work done since the proposal.** Three other sections have placeholder text or
numbers that are now wrong. Nothing already in the report has to be retracted.

---

## 1. The gap at a glance

| Result we have | Where it lives | Status in the report |
|---|---|---|
| Three-worker stack (1.5B / 3B / 7B) on Modal | `scripts/gateway.py`, `scripts/run_gateway.py` | **absent**: the whole report says two models |
| Unbudgeted Week 5 dev baselines, n=1500 | `tables/w5_baselines.csv` | **absent** |
| Unbudgeted per-question ceiling, n=1500 | `tables/w5_ceiling.csv` | **absent** |
| Stage 1 budgeted scoreboard, 8 policies x 2 datasets | `tables/w5_s1b_{math,gsm8k}_gateway_ci.csv` | **placeholder** (2.6) |
| The budget inverts the worker ordering | `tables/w5_s1_budget_effect.csv` | **absent** |
| Per-question routing ceiling and routing sensitivity | `tables/w5_s1_routing_ceiling.csv` | **absent** |
| Blind-mixture equal-cost comparison | `tables/w5_s1b_*_equal_cost_reference.csv` | **absent** |
| Confidence controller, hysteresis, start-at-medium | `tables/w5_s1c_gateway_ci.csv` | **absent** |
| Run-to-run drift, 8 policies run twice | `tables/w5_s2_replicate_drift.csv` | **absent**, and 2.4 understates noise |
| Budget curve at 1,024 / 2,048 / 4,096 | `tables/w5_s2_budget_curve.csv` | **absent**, still generating |
| Stage 1 and stage 2 preregistrations, predictions scored | `prereg/PREREG_week5_stage2.md` | **absent** |
| Modal compute spend | not yet recorded | **placeholder** (3) |
| Cady's Week 5 contributions | this repo | **incomplete** (5) |

---

## 2. One decision to make first: where the gateway work goes

Section 2.6 as drafted is a single subsection about "the out-of-the-box decision model".
What we actually have is bigger than that and splits naturally in two:

- **a systems and measurement result** (the stack, the budget, the ceiling, the
  controllers) that belongs in 2.6;
- **a methodology result** (run-to-run drift is large enough to manufacture significant
  differences at n=100) that belongs in **2.4**, which already exists and is already
  about exactly this.

I would put the drift result in 2.4 rather than 2.6. It is the stronger of the two
findings, it answers the question the report itself asks the TAs in Section 6, and it
reads as a measurement result rather than as a footnote to someone else's subsection.

Space: 2.6 as drafted below runs about one page with two figures. If you are tight,
cut the hysteresis and start-at-medium paragraph first (it is the least load-bearing),
then the budget curve figure, keeping its one-sentence conclusion.

---

## 3. Section 2.6, full replacement text

Replace the line

> *Connor: describe the out-of-the-box decision model routing questions through the gateway to the model workers, and its accuracy and cost.*

with the following. Adjust `\ref` and `\cite` keys to your template.

```latex
\subsection{Gateway: three workers under a weighted budget}

The handoff experiments above let the small model write the whole answer before
anyone decides. The gateway asks the opposite question: if a cheap controller may
switch models \emph{during} generation, under a hard spending limit, how much is
that worth? We added a 3B worker between the 1.5B and the 7B, served all three on
Modal behind one gateway, and gave a CPU controller the right to pick a worker
every 256 tokens (Figure~\ref{fig:gateway-stack}).

Cost here is \textbf{weighted emitted worker tokens} with weights 1 / 2 / 5 for the
1.5B / 3B / 7B, excluding controller, prefill and loading. Each question gets 2{,}048
weighted units, so it may buy 2{,}048 tokens from the 1.5B, 1{,}024 from the 3B or
409 from the 7B. This accounting is not the one used in
Sections~\ref{sec:baselines}--\ref{sec:routers} and the two are never put on one axis.
All gateway numbers are on 100 frozen dev questions per dataset, greedy, seed 10703.

\paragraph{Unbudgeted endpoints.} With no budget, on 1{,}500 dev questions, the three
workers are monotone in size: GSM8K 86.3 / 91.5 / 95.5 and MATH 63.3 / 73.3 / 81.1 at
mean weighted costs 299 / 614 / 1{,}445 and 608 / 1{,}229 / 3{,}062. Picking the best
worker per question with hindsight gives 96.9 on GSM8K at cost 405 and 84.8 on MATH at
1{,}522, that is 1.3 and 3.7 points above the best single worker while spending less
than a third of the 7B's bill.

\paragraph{The budget inverts the ordering.} Under the 2{,}048-unit cap that ordering
breaks, and it breaks for a mechanical reason: the 7B is cut off mid-answer on 64 of
100 MATH questions, and falls from 84.0 to 45.0 points
($-39.0$, 95\% CI $[-49.0, -29.0]$). The 1.5B loses 7.0 points to the 2{,}048 token
cap rather than to the budget, and the 3B is essentially unaffected
(Table~\ref{tab:budget-effect}). \textbf{Under a budget the most capable worker is the
worst single policy on MATH.} This is the premise the rest of the section runs on: a
router is only interesting when the workers it chooses between are not ordered.

\paragraph{Controllers.} We ran two. The first is an off-the-shelf decision model
served beside the workers (``Laya''), queried once at the start (\emph{Laya 3, once})
or at every checkpoint (\emph{Laya 3}). The second is a confidence rule of our own:
escalate one step up the cost order when the mean log-probability of the segment just
emitted falls below a threshold fit on train questions, never seeing a label
(\emph{conf 3}). Two-worker variants of each drop the 3B.

Table~\ref{tab:gateway-stage1} is the full scoreboard. Two things stand out. First,
nothing separates: on MATH every 95\% interval is about 19 points wide and every policy
overlaps every other. Second, the \emph{best single worker beats every controller on
both datasets}: always-3B reads 72.0 on MATH and 93.0 on GSM8K, above the best
controller's 63.0 and 90.0.

\paragraph{Against a blind control.} A controller that is no better than chance can
still look good if it happens to spend more, so each one is compared against the
accuracy a \emph{blind} random mixture of workers would reach at the same cost,
interpolated between registered mixtures on the 0.25 simplex. At equal cost the
gateway policies are flat: on MATH \emph{Laya 3} $+1.55$ $[-3.10, +7.06]$ and
\emph{conf 3} $+0.61$ $[-4.48, +5.55]$, on GSM8K \emph{conf 3} $+1.88$
$[-1.96, +5.76]$. The one resolved comparison is a loss: the two-worker confidence
controller on MATH reads $-8.08$ $[-17.58, -1.26]$ against its equal-cost blind
reference, because dropping the 3B leaves escalation no affordable step. At the 4{,}096
budget a second loss resolves, \emph{Laya 3} on MATH at $-5.55$ $[-9.83, -2.17]$. Across
the whole experiment two equal-cost comparisons resolve and both are controller losses;
none is a win.

\paragraph{What was there to win.} Choosing the best single worker per question with
hindsight, under the same budget, scores 96.0 on GSM8K at cost 334 and 79.0 on MATH at
732 (Figure~\ref{fig:ceiling}). On MATH that is 16 points above our best controller
\emph{while spending less than the 3B}. The gap is not mainly a router problem: on
GSM8K all three workers answer 82\% of questions identically and none answers 4\%, so
only 14\% of questions are routing-sensitive at all; on MATH that share is 46\%
(Figure~\ref{fig:sensitivity}). Expressed as the share of the always-small-to-ceiling
gap captured, \emph{conf 3} takes 0.24 of it on MATH and always-3B takes 0.67. The best
fixed policy captures more of the routing gap than our router does.

\paragraph{Where the controller does move.} Two cheap follow-ups on MATH: allowing the
rule to step back \emph{down} a worker (hysteresis, with a second threshold also fit on
train) left accuracy unchanged at 63.0 and took cost from 782 to 771; opening at the 3B
instead of the 1.5B and stepping in either direction read 71.0 at cost 1{,}095 against
always-3B's 72.0 at 1{,}075, a difference of $+1.0$ $[-6.0, +8.0]$ at 2\% more spend.
De-escalation works as a cost lever and only where there is somewhere cheaper to go.

\paragraph{The budget is a dial on one worker.} Sweeping the budget over
1{,}024 / 2{,}048 / 4{,}096 (Figure~\ref{fig:budget-curve}) shows the 1.5B gaining 3
points on MATH and losing 1 on GSM8K across a fourfold range, since 1{,}024 tokens
already covers its mean answer, while the 7B gains 66 points on both and only catches
the 3B at the top. \textbf{Only the most expensive worker is ever budget bound}, so the
inversion above is better read as the budget removing the 7B than as the budget
reordering three workers. At 1{,}024 units the cheapest worker wins outright on MATH,
60.0 against the 3B's 53.0, so even the best \emph{fixed} policy depends on the budget.

The controller's edge over always-small is non-monotone and peaks in the middle, on both
datasets: on MATH $+0.00$ $[-4.00, +4.00]$ at 1{,}024, $+5.00$ $[+1.00, +10.00]$ at
2{,}048 and $+3.00$ $[-1.00, +8.00]$ at 4{,}096. At 1{,}024 escalating costs 2 units a
token against a 1{,}024-unit allowance and is close to unaffordable; at 4{,}096 choosing
an expensive worker up front beats routing to it late. \textbf{Routing under a budget is
useful in a window, not in general}, and the window is where the cheap worker can finish
and the expensive one cannot. The one resolved reading in that table sits inside the
drift floor of Section~\ref{sec:power} and is not a finding on its own.

\paragraph{Preregistration.} The gateway stages follow a committed protocol
(\texttt{prereg/PROTOCOL.md}) and plan (\texttt{prereg/PLAN\_gateway\_midway.md}), and
stage 2 was preregistered with twelve numeric predictions committed before any of its
runs started (\texttt{prereg/PREREG\_week5\_stage2.md}); actuals are scored in
\texttt{tables/predictions\_vs\_actual\_w5s2.csv}.
```

**That table now exists.** `tables/predictions_vs_actual_w5s2.csv`, written by
`scripts/score_stage2.py`: mean absolute error 2.81 points over 26 numeric predictions,
and 5 of 9 claims held. If you want one sentence of it in the report, the honest one is
that the drift predictions were nearly exact while the low-budget accuracy predictions
were not, because we underrated how badly truncation hurts the 7B and how little it
hurts the 1.5B.

---

## 4. Section 2.4, the drift result

This is the most quotable thing we have and 2.4 is its home. Section 2.4 currently says
re-running the small model moved MATH-500 by 1.60 points. On the gateway stack it is
much worse, and we now have the distribution rather than one anecdote.

Append to 2.4:

```latex
On the gateway stack, generation noise is large enough to manufacture significant
results. We re-ran all eight stage 1 MATH policies with identical flags, roster, seed
and questions, so that each pair is one policy against itself and every resolved
difference is a false positive by construction
(Figure~\ref{fig:drift}). The mean absolute difference is 2.50 points, the largest is
5.0, and \textbf{two of the eight pairs are called resolved at the 0.05 level}: the 1.5B
alone moved $+5.0$ $[+1.0, +10.0]$ and the three-worker gateway moved $+4.0$
$[+1.0, +8.0]$. Four to five of 100 answers flip in every pair, and mean cost moves
3.3\%. Routed policies were no more stable than fixed ones (2.20 against 3.00 points of
accuracy drift, and 3.4\% against 3.1\% of cost).

The paired bootstrap resamples questions, not runs, so it does not bound this. At
$n = 100$ a resolved pair is therefore necessary and not sufficient, and we now treat no
margin under about 10 points on MATH as a finding until it is replicated. The eight
pairs here were preregistered with a predicted mean of 2.5 points and a predicted two of
eight resolved; both came in exactly.
```

Then edit the existing sentence in 2.4 so the two noise figures do not look
contradictory:

> **was:** Re-running the small model with identical settings moved MATH-500 accuracy by 1.60 points (GPU non-determinism in batched greedy decoding).
>
> **becomes:** Re-running the small model with identical settings moved MATH-500 accuracy by 1.60 points on the lab GPU (non-determinism in batched greedy decoding), and considerably more on the Modal gateway stack, which we quantify below.

---

## 5. Takeaways box

Add two bullets, and keep them at the end so the narrative arc still lands on the RL
result:

```latex
\item Under a spending limit the ordering of the workers inverts: the 7B is the worst
single policy on MATH because it is cut off on 64\% of questions. A router is only
interesting where the workers are not already ordered.
\item A per-question oracle over three workers scores 79\% on MATH at lower cost than
the 3B, 16 points above our best controller. But run-to-run drift on the serving stack
calls two of eight policy-versus-itself pairs significant at 0.05, so no margin of this
size is a finding at $n = 100$ without replication.
```

---

## 6. Figures

Five new PNGs, all at `plots/`, all regenerated by `python scripts/plots_report.py`.
Colours are the same validated palette as your existing Figures 1 and 2, so the report
stays visually consistent. The images carry no caption text of their own: everything a
reader needs is in the `\caption{}` blocks below.

### `plots/w5_report_gateway_stack.png`

What the gateway is, since the report has no picture of it. Question, CPU controller,
three workers with their per-token weights, the 256-token checkpoint loop, and the three
stopping rules.

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{plots/w5_report_gateway_stack.png}
\caption{The gateway. A CPU controller picks a worker, receives 256 tokens and their
mean log-probability, and may switch workers mid-answer. Cost is weighted emitted worker
tokens at 1 / 2 / 5 per token, excluding controller, prefill and loading. A question
stops when the answer ends, when the 2{,}048 token cap is hit, or when its 2{,}048
weighted units are spent, which buys 2{,}048 tokens from the 1.5B, 1{,}024 from the 3B
or 409 from the 7B.}
\label{fig:gateway-stack}
\end{figure}
```

### `plots/w5_report_ceiling.png`

**The most important figure.** Every stage 1 policy as a row with its 95\% interval,
ordered by cost, with the per-question oracle as a vertical line. It shows at a glance
that (a) nothing separates, (b) the controllers are clustered at the cheap end, (c) the
ceiling is far to the right of all of them, and on MATH it is to the right of the 3B
while costing less.

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{plots/w5_report_ceiling.png}
\caption{Stage 1 gateway policies against the per-question ceiling, 100 dev questions
each. Bars are 95\% paired bootstrap intervals; the number beside each row is accuracy
and, in brackets, mean weighted cost. No pair separates, and on MATH the hindsight pick
scores 79 at cost 732, above every real policy and below the 3B's bill.}
\label{fig:ceiling}
\end{figure}
```

### `plots/w5_report_sensitivity.png`

How many questions routing could possibly change. One compact strip, two bars. Explains
why GSM8K is a dead end for this work and MATH is not.

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{plots/w5_report_sensitivity.png}
\caption{Share of the 100 dev questions all three workers answer correctly, share where
routing can change the outcome, and share no worker answers, under the 2{,}048 unit
budget. On GSM8K only 14\% of questions are routing-sensitive, which bounds what any
router can win there.}
\label{fig:sensitivity}
\end{figure}
```

### `plots/w5_report_drift.png`

Eight policies, each run twice with identical settings, with the two false positives
marked. Goes beside Section 2.4.

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{plots/w5_report_drift.png}
\caption{The same MATH policy run twice on the same questions with identical flags.
Every interval that misses zero is a false positive by construction, and two of eight
do, at a nominal 5\%.}
\label{fig:drift}
\end{figure}
```

### `plots/w5_report_budget_curve.png`

Accuracy against the weighted budget. All 26 stage 2 runs are in. The 7B line is the
only one that moves on either panel, which is the whole point of the figure.

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{plots/w5_report_budget_curve.png}
\caption{Accuracy against the weighted budget, 100 dev questions per point. The 2{,}048
token cap and the 4{,}096 context are fixed at every budget, so at 4{,}096 units the
1.5B and 3B are bound by the cap and not by the budget and their curves saturate by
construction. Only the 7B is budget bound across the whole range, and it is the only
curve that moves.}
\label{fig:budget-curve}
\end{figure}
```

---

## 7. Tables

### Table: the budget inverts the ordering

From `tables/w5_s1_budget_effect.csv`.

```latex
\begin{table}[t]
\centering
\begin{tabular}{llrrrr}
\toprule
Dataset & Worker & Uncapped & Under budget & Difference [95\% CI] & Cut off \\
\midrule
GSM8K & 1.5B & 88.0 & 88.0 & $0.0$ $[-3.0, +3.0]$ & 1 \\
GSM8K & 3B   & 95.0 & 93.0 & $-2.0$ $[-5.0, 0.0]$ & 1 \\
GSM8K & 7B   & 94.0 & 89.0 & $-5.0$ $[-10.0, -1.0]$ & 10 \\
MATH  & 1.5B & 65.0 & 58.0 & $-7.0$ $[-12.0, -3.0]$ & 9 \\
MATH  & 3B   & 74.0 & 72.0 & $-2.0$ $[-8.0, +3.0]$ & 14 \\
MATH  & 7B   & 84.0 & 45.0 & $-39.0$ $[-49.0, -29.0]$ & 64 \\
\bottomrule
\end{tabular}
\caption{The same worker on the same 100 questions, uncapped and under a 2{,}048 unit
weighted budget. ``Cut off'' counts questions that hit the budget or the 2{,}048 token
cap. The 7B is the only worker the budget really binds, and it falls below both cheaper
workers on MATH.}
\label{tab:budget-effect}
\end{table}
```

### Table: the stage 1 scoreboard

From `tables/w5_s1b_math_gateway_ci.csv` and `tables/w5_s1b_gsm8k_gateway_ci.csv`,
with the equal-cost column from `tables/w5_s1b_*_equal_cost_reference.csv`.

```latex
\begin{table}[t]
\centering
\begin{tabular}{lrrrrrr}
\toprule
& \multicolumn{3}{c}{MATH} & \multicolumn{3}{c}{GSM8K} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Policy & Acc. & Cost & vs blind & Acc. & Cost & vs blind \\
\midrule
1.5B alone        & 58.0 & 648  & ---            & 88.0 & 309  & --- \\
3B alone          & 72.0 & 1075 & ---            & 93.0 & 602  & --- \\
7B alone          & 45.0 & 1861 & ---            & 89.0 & 1421 & --- \\
Laya 3, once      & 58.0 & 646  & out of range   & 88.0 & 297  & out of range \\
Laya 3            & 60.0 & 661  & $+1.55$        & 87.0 & 297  & out of range \\
Laya 2            & 62.0 & 775  & $-0.18$        & 88.0 & 470  & $-2.75$ \\
conf 2            & 61.0 & 986  & $\mathbf{-8.08}$ & 90.0 & 389 & $+0.64$ \\
conf 3            & 63.0 & 782  & $+0.61$        & 90.0 & 316  & $+1.88$ \\
\midrule
Best per question & 79.0 & 732  & ---            & 96.0 & 334  & --- \\
\bottomrule
\end{tabular}
\caption{Stage 1 gateway policies, 100 dev questions, 2{,}048 weighted units per
question. Cost is mean weighted emitted worker tokens. ``vs blind'' is the paired
difference against a random mixture of workers at the same cost; only the bold entry is
resolved at 0.05, and it is a loss. Every accuracy interval is about 19 points wide on
MATH and 13 on GSM8K.}
\label{tab:gateway-stage1}
\end{table}
```

### Table: drift (optional, the figure may be enough)

From `tables/w5_s2_replicate_drift.csv`. Use this only if you cut
Figure~\ref{fig:drift}; do not use both.

| Policy | Run 1 | Run 2 | Difference [95% CI] | Answers flipped |
|---|---|---|---|---|
| 1.5B alone | 58.0 | 63.0 | **+5.0 [+1.0, +10.0]** | 5 |
| 3B alone | 72.0 | 71.0 | −1.0 [−5.0, +3.0] | 5 |
| 7B alone | 45.0 | 42.0 | −3.0 [−8.0, +1.0] | 5 |
| Laya 2 | 62.0 | 63.0 | +1.0 [−3.0, +5.0] | 5 |
| Laya 3 | 60.0 | 64.0 | **+4.0 [+1.0, +8.0]** | 4 |
| Laya 3, once | 58.0 | 60.0 | +2.0 [−2.0, +6.0] | 4 |
| conf 2 | 61.0 | 63.0 | +2.0 [−2.0, +6.0] | 4 |
| conf 3 | 63.0 | 61.0 | −2.0 [−6.0, +2.0] | 4 |

---

## 8. Everything else that needs editing

### Abstract (page 1)

The abstract says "Using Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct". That is no
longer true of the whole project. Two changes:

1. After "Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct", add "(and a 3B worker in the
   gateway experiments)".
2. Insert a new numbered item between (vi) and the "We then (vii) trained" sentence:

> (vii) build a three-worker gateway under a hard spending limit and find that the limit
> inverts the ordering of the workers, that a per-question oracle would score 79% on
> MATH while spending less than the 3B, and that run-to-run drift on the serving stack
> is large enough to make two of eight policy-versus-itself comparisons significant at
> 0.05,

then renumber the existing (vii) to (viii).

### Section 1, "Changes since the proposal"

Add a fifth item:

> (5) A third worker (Qwen2.5-3B-Instruct) was added for the gateway experiments, and
> the gateway prices a question in weighted emitted worker tokens under a hard
> per-question budget, which is a different accounting from the reward in (1.1) and is
> never mixed with it.

### Section 3, "Datasets, Environments, and Resources"

Three placeholders to fill and one addition.

- **"plus about GPU-hours for the warm-up data, warm-up N training and GRPO pilot"**:
  the number is missing. Varun has it.
- **"Plus Modal . All runs are Modal hours/credits used"**: this is garbled placeholder
  text. Replace with the real Modal spend. I do not have the credit figure; it is on the
  Modal dashboard under this workspace. The run count is available locally if useful:
  43 gateway runs of 100 questions each across stage 1 and stage 2, plus the
  1,500-question unbudgeted baselines, all on Modal containers.
- **Add an environment line** for the gateway:

> \item \textbf{Gateway.} Three Qwen2.5-Instruct workers (1.5B / 3B / 7B) served on
> Modal behind one gateway with a CPU controller. Greedy, temperature 0, 2,048 max new
> tokens, 4,096 context, 256-token checkpoints, seed 10703. Cost is weighted emitted
> worker tokens at 1 / 2 / 5, excluding controller, prefill and loading; each run writes
> that accounting string into its own manifest so two accountings cannot be mixed.

### Section 4, "Updated Plan and Next Steps"

The plan says nothing about the gateway line of work. Add to the Nov 26--29 bullet, or
as its own bullet:

> \item \textbf{Nov 22--26, gateway.} Finish the budget curve on both datasets, then
> test the one thing the ceiling points at: the oracle picks the 1.5B on 72 of 100 MATH
> questions and the 7B on 9, so the winning decision is mostly "stay cheap", not
> "escalate". Build an offline routing simulator from a branching-continuation log on
> train so controllers can be compared without new generation, and re-test the best one
> at $n \geq 300$, which the drift measurement says is the minimum for a 5-point claim.

Also add to **Risks and mitigation**:

> (f) Run-to-run drift on the serving stack is about 2.5 points on MATH and manufactures
> false positives at $n = 100$: every gateway claim is replicated or re-measured at a
> larger $n$ before it enters the final report.

### Section 5, "Team Contributions"

**Connor's entry** has a placeholder: "project add details framing in the proposal".
Fix that, and his gateway sentence should now say what the gateway did rather than that
it exists.

**Cady's entry** stops at Week 5 infrastructure and is missing all of the gateway work.
Suggested replacement:

> \item \textbf{Cady He}: independent replication of all Week 2 tables; cheap-agreement
> study (7 definitions $\times$ 6 truncations); bootstrap intervals, power analysis,
> majority-vote and random-routing baselines; Week 5 train/dev/test protocol; Modal
> generation infrastructure and the sampling-path fix; the 3B worker and the unbudgeted
> three-worker baselines and ceiling; the budgeted gateway experiment design, its
> blind-mixture control and equal-cost comparison; the confidence controller, its
> train-fit thresholds, hysteresis and start-worker variants; the per-question routing
> ceiling; the run-to-run drift measurement; the budget sweep; and the stage 1 and stage
> 2 preregistrations.

### Section 6, "Reflection and Feedback"

Feedback question (3) asks "whether paired bootstrap tests are an adequate basis for our
comparisons at our sample sizes". We now have the answer and should say so rather than
ask it blind. Suggested rewrite of that clause:

> (3) we now have a partial answer to our own question about paired bootstrap tests:
> running eight policies twice each with identical settings, two of the eight
> policy-versus-itself comparisons came out significant at 0.05, because the bootstrap
> resamples questions and not runs. We would welcome feedback on whether replication is
> the right correction or whether the run should enter the resampling directly.

Also worth adding one sentence to the reflection paragraph, since it is the honest
summary of the gateway work:

> The gateway work added a third kind of self-check: before asking whether a router
> helps, measure how many questions it could possibly change. On GSM8K that is 14\%,
> which explains several of our flat results better than any property of the routers
> does.

---

## 9. Rules not to break when merging this in

These are the ways this section can accidentally become wrong.

1. **Three cost accountings now exist and none converts to another.**
   `week1_prefix`/`week2_full_small` for Weeks 1--4, `week5_unbudgeted_weighted_tokens`
   for the n=1500 baselines, and `weighted emitted worker tokens; excludes controller,
   prefill, and loading` for everything through the gateway. Table 2's "% of large model
   cost" is a fourth presentation. **Never put two on one axis or in one table.** This
   is rule 5 of `prereg/PROTOCOL.md`.
2. **"MATH" in the gateway section is the Week 5 MATH dev split, not MATH-500.** The
   report uses MATH-500 everywhere above. Say "MATH dev" in the gateway section.
3. **n = 100 for every gateway number, 1,500 for the unbudgeted baselines, 1,319/500 for
   Weeks 1--4.** Each table should state its own n.
4. **Do not describe any gateway margin as a finding without the drift caveat.** Two of
   eight self-comparisons resolved; the honest phrasing is in Section 4 above.
5. The report's Figure 1 and 2 use a different cost axis from Figure~\ref{fig:ceiling}.
   If a reader flips between them the numbers will not line up, so the gateway figures
   say their accounting in the caption.

---

## 10. Checklist

- [ ] Abstract: add the 3B worker and the new item (vii), renumber the old (vii)
- [ ] Section 1: add change (5) about the third worker and the budget accounting
- [ ] Section 2.4: append the drift paragraph, soften the 1.60-point sentence
- [ ] Section 2.4: add Figure `w5_report_drift.png`
- [ ] Section 2.6: replace the placeholder with the draft in part 3
- [ ] Section 2.6: add Figures `w5_report_gateway_stack.png`, `w5_report_ceiling.png`, `w5_report_sensitivity.png`, `w5_report_budget_curve.png`
- [ ] Section 2.6: add Tables `tab:budget-effect` and `tab:gateway-stage1`
- [ ] Takeaways box: add the two bullets
- [ ] Section 3: fill the GPU-hours number (Varun)
- [ ] Section 3: fill the Modal credit figure, replace the garbled placeholder
- [ ] Section 3: add the gateway environment bullet
- [ ] Section 4: add the gateway next-steps bullet and risk (f)
- [ ] Section 5: fix Connor's "add details" placeholder
- [ ] Section 5: replace Cady's contribution list
- [ ] Section 6: rewrite feedback question (3), add the reflection sentence

All 26 stage 2 runs are complete, the figures are regenerated from them, and
`tables/predictions_vs_actual_w5s2.csv` exists. Nothing in this document is waiting on a
run.
