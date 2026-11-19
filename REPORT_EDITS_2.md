# Second pass: what changed since REPORT_EDITS.md

You have already merged `REPORT_EDITS.md`. Since then the last 3 of 26 stage 2 runs
landed, so the budget curve is complete and the pre-registration is scored. Seven places
in your merged report need changing. Nothing else does.

The short version: **the budget-curve paragraph was written against two of the three
budgets and its conclusion has since sharpened**, a second blind-control loss turned up
at 4,096, and the prediction table that paragraph cites now exists.

---

## 1. §2.6, the budget paragraph (the only substantial rewrite)

This one was drafted when only 1,024 and 2,048 had landed. The 4,096 point changes what
it concludes, so replace the whole paragraph rather than patching numbers into it.

**Find** the paragraph beginning `\paragraph{The budget is a dial on one worker.}`
It currently contains the phrase *"shows the 1.5B flat across a fourfold range on both
datasets"* and ends at *"the window is where the cheap worker can finish and the
expensive one cannot."*

**Replace with:**

```latex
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
```

**Why it changed.** The old version said the 1.5B was flat and the 7B moved, which is
true but reads as a fact about two workers. With 4,096 in hand the 7B gains 66 points on
both datasets while the 1.5B gains 3 and loses 1, and the claim becomes a fact about the
budget: it only ever binds the most expensive worker. The stage 1 headline, that the
budget inverts the ordering, is a consequence of that rather than a separate finding.

Two numbers are new and worth not losing: **always-small beats always-3B on MATH at
1,024** (60.0 to 53.0), which means the best fixed policy is budget-dependent, and the
peak at 2,048 now has a third point on either side of it, so the window claim is
measured rather than asserted.

---

## 2. §2.6, the blind-control paragraph

A second equal-cost loss resolved at the 4,096 budget. This matters more than its size
suggests: it means every resolved equal-cost comparison in the experiment is a
controller losing.

**Find** the sentence ending *"because dropping the 3B leaves escalation no affordable
step."* and **append** to that same paragraph:

```latex
At the 4{,}096
budget a second loss resolves, \emph{Laya 3} on MATH at $-5.55$ $[-9.83, -2.17]$. Across
the whole experiment two equal-cost comparisons resolve and both are controller losses;
none is a win.
```

Source: `tables/w5_s2_b4096_equal_cost_reference.csv`.

---

## 3. §2.6, the pre-registration paragraph

`tables/predictions_vs_actual_w5s2.csv` now exists, so the caveat I attached to that
paragraph is void and the clause citing it can stay as written. Nothing to change in the
LaTeX itself.

**Optional**, if you have a line to spare, add after it:

```latex
Across 26 numeric stage 2 predictions the mean absolute error is 2.81 points and 5 of 9
registered claims held. The drift predictions were nearly exact; every substantial miss
ran one way, underrating how badly the 2{,}048 token cap hurts the 7B and how little it
hurts the 1.5B.
```

I would include it. It is the sentence that makes the pre-registration mean something
rather than being a procedural note, and admitting a systematic miss is stronger than
reporting a hit rate.

---

## 4. Abstract, item (vii)

The item I gave you says the spending limit *"inverts the ordering of the workers"*.
That is now the weaker statement of the two.

**Find** in your new item (vii): *"find that the limit inverts the ordering of the
workers"*

**Replace with:** *"find that the limit binds only the most expensive worker, which
inverts the ordering"*

Everything after that in the item stands.

---

## 5. Takeaways box, first new bullet

**Find** the bullet beginning *"Under a spending limit the ordering of the workers
inverts"*.

**Replace with:**

```latex
\item A spending limit binds only the most expensive worker: across a fourfold budget
range the 7B gains 66 points while the 1.5B gains 3. That inverts the worker ordering in
the middle of the range, and it is the only place our router pays, so routing under a
budget is useful in a window rather than in general.
```

This folds the old bullet and the window finding into one, which is the honest summary
of the whole gateway section and costs you no extra line.

---

## 6. Figures: one file to re-copy

**If you copied the caption-free set, you need `w5_report_budget_curve.png` and nothing
else.** It gained the three MATH points at 4,096. Every other figure is byte-identical
to what you already have.

```bash
cp plots/w5_report_budget_curve.png <your report's figure dir>
```

If you are not sure which set you copied, the caption-free ones have no grey paragraph
of text under the plot. Where they do, re-copy these four as well:

```bash
cp plots/w5_report_{gateway_stack,ceiling,drift}.png <your report's figure dir>
```

`w5_report_sensitivity.png` has not changed since the first version either way; it never
carried a caption block to strip.

The captions in `REPORT_EDITS.md` are unchanged except for the budget curve one, which
lost its "currently partial" note. If you pasted that note, delete it.

---

## 7. Optional: a table for the window

The budget-curve figure cannot show confidence intervals, and the window claim is the
one readers will push on. If §2.6 has room, this table carries it precisely. Skip it if
you are tight; the paragraph in part 1 states the same numbers.

```latex
\begin{table}[t]
\centering
\begin{tabular}{lcc}
\toprule
Budget & MATH & GSM8K \\
\midrule
1{,}024 & $+0.00$ $[-4.00, +4.00]$ & $+0.00$ $[-4.00, +4.00]$ \\
2{,}048 & $+5.00$ $[+1.00, +10.00]$ & $+2.00$ $[-2.00, +6.00]$ \\
4{,}096 & $+3.00$ $[-1.00, +8.00]$ & $+1.00$ $[+0.00, +3.00]$ \\
\bottomrule
\end{tabular}
\caption{The confidence controller against always-small, paired on the same 100
questions inside each budget and never across budgets. The edge is non-monotone on both
datasets and peaks at 2{,}048, where the 1.5B can finish an answer and the 7B cannot.
The one interval that excludes zero is smaller than the run-to-run drift measured in
Section~\ref{sec:power}.}
\label{tab:window}
\end{table}
```

---

## Checklist

- [ ] §2.6: replace the budget paragraph (part 1)
- [ ] §2.6: append two sentences to the blind-control paragraph (part 2)
- [ ] §2.6: add the pre-registration scoring sentence (part 3, optional but recommended)
- [ ] Abstract: six-word fix in item (vii) (part 4)
- [ ] Takeaways: replace the first new bullet (part 5)
- [ ] Re-copy `w5_report_budget_curve.png`, and only that, if you took the caption-free set (part 6)
- [ ] Delete the "currently partial" note from the budget-curve caption if you pasted it
- [ ] Optional: add the window table (part 7)

Nothing here is waiting on a run. All 26 stage 2 conditions are scored and committed.
