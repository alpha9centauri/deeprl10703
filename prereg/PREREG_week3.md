# handoff-rl, Week 3 pre-registration — cheap agreement by truncation

Written and committed **before any truncated agreement score was computed**.
Current time at writing: **2026-11-16**. Earlier pre-registrations: `PREREG.md`
(Week 1), `PREREG_week2.md` (Week 2 part 1), `PREREG_week2b.md` (Week 2 part 2).
Cost accounting, the "big alone means the Week 1 system" convention, and the half
split seed **20261104** all carry over unchanged.

Cost rule: `cost = small_tokens x 1 + big_tokens x c_b`, `c_b = 5` main. **Every**
small token generated counts, extra samples included.

CPU only. No new generation: this works entirely from
`results/raw/small-samples4-*.jsonl`.

---

## The question

Sample agreement is the best predictor of "the greedy small answer is right" that
this project has found (AUC 0.8666–0.9412), and it is priced out of every tight
budget because each sample is charged in full. Does it survive if the samples are
truncated to their first N tokens?

## What is measured

For N in **25, 50, 100, 150, 200, 300, full** and k in **2, 3, 4**, on each dataset:

- the agreement score under each definition below,
- its **AUC for "the Week 1 greedy small answer is right"**,
- the **mean extra-token cost**, `sum over the k samples of min(N, sample length)`.

The deliverable is AUC against mean extra-token cost, per dataset.

Truncating saved text is a faithful simulation of generating with
`max_tokens = N`, because decoding is autoregressive and a prefix does not depend
on the cap. So the cost above is the cost a real system would pay.

### The definitions, fixed in advance

A sample truncated to 50 tokens has usually not reached its `\boxed{}`, so
"agrees with the greedy answer" has to be redefined. Four definitions, committed
here:

- **D1 `boxed_strict`** — the shipped definition applied to truncated text:
  fraction of the k truncated samples whose own `\boxed{}` answer is math-verify
  equivalent to the greedy answer. A truncation containing no box counts as
  disagreeing. This is the **control**; it is expected to collapse at small N, and
  its job is to show that the problem is real.
- **D2 `last_number`** — the last numeric literal in the truncated sample, compared
  for equivalence against the greedy answer. No number present counts as
  disagreeing. Rationale: chain-of-thought arithmetic carries a running result
  forward, and the final answer often appears in prose before it is boxed.
- **D3 `pairwise_self`** — model-free, and never looks at the greedy answer.
  Over all pairs of the k truncated samples, the fraction whose last numeric
  literals are equivalent. Rationale: the cheapest possible signal, needing no
  sample to finish and no reference answer. At k=2 it takes only two values, which
  caps how well it can rank.
- **D4 `prefix_overlap`** — token 5-gram Jaccard similarity between each truncated
  sample and the greedy answer truncated to the same N, averaged over the k
  samples. Continuous rather than few-valued, so it can rank more finely.

Answer equivalence is `math-verify`, as everywhere else in this project.

### Method notes

AUC is threshold-free, so the curve itself requires no fitting and no
cross-fitting. Any threshold or fitted combiner reported later — a Router 3
recomputation, say — is cross-fitted on the two halves with split seed
**20261104**, as in Weeks 2 and 2b.

---

## Predictions

### The reference points to beat

At `c_b = 5` the existing agreement points on GSM8K are AUC 0.8666 at extra cost
594.9 (k=2), 0.8957 at 892.2 (k=3), 0.9093 at 1194.4 (k=4). A truncated point is
only interesting if it is **well below 594.9**, which means k=4 at N ≤ 100 (cost
about 100/200/390 at N = 25/50/100) or k=2 at N ≤ 200.

### Predicted AUC, GSM8K, k=4

| N | D1 boxed_strict | D2 last_number | D3 pairwise_self | D4 prefix_overlap |
|---|---|---|---|---|
| 25 | 0.50 | 0.62 | 0.58 | 0.58 |
| 50 | 0.51 | 0.70 | 0.66 | 0.65 |
| 100 | 0.57 | 0.79 | 0.75 | 0.70 |
| 150 | 0.66 | 0.84 | 0.80 | 0.73 |
| 200 | 0.76 | 0.87 | 0.83 | 0.75 |
| 300 | 0.88 | 0.90 | 0.86 | 0.76 |
| full | 0.9093 *(known)* | 0.91 | 0.88 | 0.76 |

### Predicted AUC, MATH-500, k=4

Samples average 585 tokens here against 297 on GSM8K, so a given N is a smaller
fraction of the reasoning and truncation should bite harder.

| N | D1 boxed_strict | D2 last_number | D3 pairwise_self | D4 prefix_overlap |
|---|---|---|---|---|
| 50 | 0.50 | 0.62 | 0.58 | 0.60 |
| 100 | 0.52 | 0.68 | 0.63 | 0.64 |
| 200 | 0.58 | 0.75 | 0.70 | 0.68 |
| 300 | 0.65 | 0.80 | 0.74 | 0.70 |
| full | 0.9412 *(known)* | 0.93 | 0.86 | 0.72 |

### The headline predictions

1. **No cheap point clears AUC 0.85.** I predict **no definition reaches AUC ≥ 0.85
   below extra cost 400 on either dataset**. On GSM8K I expect the best cheap point
   to be D2 at N = 100, k = 4: about **AUC 0.79 at cost 390**, against 0.8666 at
   cost 595 for the existing k=2 full. So: substantially cheaper, meaningfully
   worse, and therefore a **partial negative** — an efficiency frontier rather than
   a free lunch.
2. **The curve degrades smoothly, not off a cliff.** D2 and D3 lose AUC gradually
   with N. D1 is the exception and collapses toward 0.5 below N = 100.
3. **More, shorter samples beat fewer, longer ones at equal cost.** At a fixed
   extra cost of about 200, I predict k=4 at N=50 beats k=2 at N=100 on AUC, on
   both datasets, because agreement's signal comes from variance across samples
   rather than from depth within one. This is the prediction I hold most loosely
   and would find most interesting if it failed.
4. **D2 beats D1 at every N below full**, and the two converge as N approaches the
   full sample length.
5. **D3 is within 0.05 AUC of D2 at every N on GSM8K.** If true, that matters out
   of proportion to its size: D3 needs no reference answer at all, so it could be
   computed without the greedy answer having been generated.
6. **D4 is the weakest** and saturates early, below AUC 0.80 everywhere. Surface
   overlap of reasoning text is a crude proxy for agreeing on an answer.

### What would make me doubt the result

- A truncated AUC **above** the full-sample AUC by more than noise, which would
  suggest the truncated score is leaking something about correctness other than
  agreement — for example length, since a sample that has finished by N=50 is a
  short one, and short answers are more often right.
- D1 above 0.6 at N = 25, which would mean boxes appear far earlier than the
  handover's description of the data implies.
- Any AUC below 0.5 by more than noise, which would mean a sign error.

### A confound to report, not to fix

Truncation at a fixed N makes "did this sample finish" an implicit feature, and
finishing early correlates with the question being easy and the answer being right.
So part of any surviving signal at small N may be length, not agreement. I will
measure this directly by reporting the AUC of **"fraction of the k samples that
finished within N"** on its own, as a baseline that uses no agreement information
whatsoever. If that baseline alone explains most of the AUC at small N, the cheap
operating point is not really an agreement signal and should not be sold as one.
I predict that length baseline reaches **AUC 0.70 at N=50 and 0.74 at N=100** on
GSM8K, i.e. that it explains a substantial part of D2's cheap-end performance but
not all of it.

---

## Amendment 1, before any AUC was computed

While smoke-testing the extractors on three GSM8K samples — their **text
structure only**, no agreement score and no AUC computed — the `last_number`
definition turned out to be measuring something other than what it was meant to.
The small model opens with an enumerated plan, so the last numeric literal in a
short prefix is usually a **list marker**, not an intermediate result:

| N | last numeric literal | what it came from |
|---|---|---|
| 25 | `1` | `1. Calculate the` |
| 50 | `3` | `3. Calculate how many eggs` |
| 100 | `1` | `Step 1: Calculate the total number` |

D2 as pre-registered would therefore be depressed at small N by list numbering
rather than by anything about reasoning agreement, which is not the question.

`last_number` is **kept exactly as pre-registered** and still reported, because it
was committed to and because it is the honest "naive extractor" baseline. Two
variants are added:

- **D2b `last_equals_number`** — the last number that directly follows an `=`
  sign. In chain-of-thought arithmetic that is where a computed result appears, so
  it targets the intermediate result D2 was aiming at. If no `=` has occurred yet
  within N, the score is "no answer", counting as disagreement.
- **D3b `pairwise_self_equals`** — `pairwise_self` using the same `=` extractor,
  since otherwise it inherits the same list-marker problem.

### Predictions for the amendment, committed before running

GSM8K, k = 4:

| N | D2b `last_equals_number` | D3b `pairwise_self_equals` |
|---|---|---|
| 25 | 0.55 | 0.53 |
| 50 | 0.72 | 0.68 |
| 100 | 0.82 | 0.77 |
| 150 | 0.86 | 0.81 |
| 200 | 0.88 | 0.84 |
| 300 | 0.90 | 0.86 |

MATH-500, k = 4: D2b 0.63 at N=100, 0.78 at N=300. MATH-500 answers are often
non-numeric (expressions, intervals, surds), so I expect the `=` extractor to help
less there than on GSM8K, and both number-based definitions to trail
`boxed_strict` once N is large enough for boxes to appear.

I predict **D2b beats D2 at every N from 50 to 200 on GSM8K**, and that this moves
the best cheap point up but still **not to AUC 0.85 below extra cost 400** — the
headline prediction is unchanged.
