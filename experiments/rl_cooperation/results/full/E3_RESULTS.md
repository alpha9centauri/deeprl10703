# E3 results: should the 7B restart, continue, or read a draft?

MATH dev, run 2026-12-01. Preregistered in `prereg/PREREG_DEEP.md` (commit `e605538`),
before E3's data existed. Scored by `e3/analyze.py`; per-prefix outcomes in
`e3_prefixes.csv`, tests in `e3_tests.json`.

## Setup

The 1.5B's greedy answer to each dev question, cut at the last line break at or before
128, 256 and 512 tokens: 3,476 prefixes from 1,499 questions, 1,495 of them from answers
the 1.5B ultimately got wrong. The 7B, greedy, takes over three ways:

- **restart**: the question alone, E1's cached answer
- **continue**: the partial placed as the start of its own answer
- **draft**: the partial shown as a colleague's possibly wrong attempt

Every comparison is paired on the same prefix. Intervals come from a bootstrap that
resamples questions, since a question's three cuts are not independent.

## Preregistered tests, all hold

| test | result | Holm p | predicted |
|---|---|---|---|
| **H3.1** 1.5B wrong: restart minus continue, accuracy | **+18.8** points [+15.2, +22.4] | < 0.0001 | +12 (surprised outside 4 to 25) |
| **H3.2** 1.5B right: continue's 7B-token saving against restart | **44%** [43%, 46%] | < 0.0001 | 45% |
| **H3.3** 1.5B wrong: draft minus continue, accuracy | **+5.2** points [+2.8, +7.5] | < 0.0001 | +8 (surprised outside 0 to 20) |

## The pattern

| | cut | restart | continue | draft | prefixes |
|---|---|---|---|---|---|
| **1.5B wrong** | 128 | 56.4 | 46.3 | 50.1 | 553 |
| | 256 | 56.3 | **35.0** | 40.8 | 554 |
| | 512 | 53.4 | **25.8** | 32.0 | 388 |
| **1.5B right** | 128 | 97.5 | 98.4 | 97.5 | 922 |
| | 256 | 97.0 | 97.6 | 97.9 | 804 |
| | 512 | 94.5 | 94.1 | 94.9 | 255 |

**The 7B inherits the small model's mistakes, and the more wrong work it receives, the
worse it does.** The gap between restart and continue on wrong answers grows from
10 points at 128 tokens to 21 at 256 and 28 at 512. Restart is flat, because it never
sees the prefix.

**Calling the partial an untrusted draft only partly helps.** It recovers about 4 to 6
points over continuing, then degrades the same way. A long wrong draft anchors the 7B
whatever it is told.

**On answers that were on track, the mode barely matters for accuracy** (94% to 98% in
every mode), and continuing uses 44% fewer 7B tokens.

## What it means

**For this pair of models, the best way to hand over depends on whether the attempt is
on track, which is exactly what the small model is unsure of when it asks.** Continue is
cheaper when the attempt is sound and costly when it is not. A policy that hands off
because it predicts failure, as E1's does, mostly hands off failing prefixes, and for
those restart is right by 19 points. Continue's saving falls mostly on prefixes that did
not need a handoff, where letting the 1.5B finish is cheaper still.

**The closest prior work builds around continuation.** SplitReason, RelayLLM and PyroDash
hand off spans within one shared chain. These results say that design pays a growing
accuracy cost whenever the small model's work is wrong, and it is wrong exactly when a
handoff is needed.

**For E4b (restart or continue, learned by RL):** the preregistration's "what would change
our minds" was that continue might match restart on wrong prefixes. It does not, by a wide
margin. The restart-or-continue choice therefore has a clear right answer for the
handoffs a good policy makes, so E4b is less likely than E4a to find something new. That is
a reason to keep it as the stretch it already is.

## Limits

- **"Wrong" means the 1.5B's full answer was wrong.** A 128-token prefix of an answer that
  failed later may still be sound itself, which is part of why continue loses only 10
  points at 128 tokens.
- Greedy decoding, MATH dev, this pair of models, and prefixes cut at line breaks.
