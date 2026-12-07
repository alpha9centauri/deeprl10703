# When should a math router delegate?

**On 2,400 new Numina questions, the outcome-enriched RL gateway scored 47.82%, handoff alone 47.93%, and the combined policy 48.27% at equal cost.** Random routing scored 46.06% and the supervised combined initializer 48.38%. The worker's generation trajectory raised the probe's AUC for predicting a 7B win on disagreements from 0.527 to 0.605. Its incremental effect on combined routing accuracy was +0.31 pp [−0.43, +1.06]. [Diverse training and worker-state results](DIVERSE_RESULTS.md) · [Poster figure](results/diversity/diverse-routing.pdf)

**A worker-informed RL gateway beat random routing on a separate 3,494-question MATH evaluation.** It scored 67.39% versus 65.22% at equal weighted output cost, a gain of +2.16 percentage points (paired 95% interval [+1.44, +2.90]). Adding a checkpoint gave 67.37%. The supervised worker probe alone reached 67.66%, so the gain over random is attributable to a system that already had a strong worker-specific signal. The measured incremental effect of RL over that probe was −0.27 pp [−0.72, +0.18]. [Poster figure (PDF)](results/poster-summary.pdf) · [Independent follow-up](#independent-math-follow-up)

**On the original 4,500-question MATH test, none of the three registered comparisons established an advantage.** At the same worker-token budget, random routing scored 64.56%, the RL-trained gateway scored 64.38%, handoff alone scored 64.52%, and the combined policy scored 64.27%. Five training seeds shared the same test questions and worker outputs. [Research note (PDF)](paper.pdf) · [Protocol](PROTOCOL.md) · [Development freeze](results/freeze.json)

![MATH accuracy versus weighted output cost and three paired differences](results/gateway-handoff.png)

**Figure 1.** The star shows the historical native handoff at its achieved cost. The three colored markers compare the new policies at 56.5% of direct 7B cost. The right panel gives paired 95% intervals in percentage points. [Vector PDF](results/gateway-handoff.pdf)

## Primary MATH comparisons

| Method | Accuracy at 1,770.6 weighted tokens (%) | Fixed-threshold accuracy (%) | Fixed-threshold cost |
| --- | ---: | ---: | ---: |
| Question-independent random | 64.56 | — | — |
| Gateway alone | 64.38 | 64.65 | 1,798.7 |
| Handoff alone at 256 tokens | 64.52 | 65.36 | 1,864.8 |
| Gateway and handoff | 64.27 | 64.48 | 1,793.3 |
| Warm-up SFT alone | 64.31 | 64.45 | 1,786.7 |
| Continued reward-weighted SFT | 64.29 | 64.55 | 1,797.4 |
| Centered GRPO gateway | 64.36 | 64.61 | 1,796.3 |
| Frozen Laya | 64.35 | 64.76 | 1,816.7 |
| Refit ridge gateway | 64.73 | 65.49 | 1,843.4 |
| E1 A1 supervised worker-embedding router | 65.71 | 67.09 | 1,937.2 |

The fixed-threshold columns show deployment with the cutoff selected on development. A single cutoff changes realized cost when question difficulty or answer lengths change. The matched column mixes two adjacent frozen policies to hit the same test budget. Only costs enter the mixing coefficient. The direct workers provide the endpoints. The 1.5B worker scored 55.13% at 615.6 units and the 7B worker scored 75.69% at 3,133.8 units. [Operating points and intervals](results/operating-points.csv)

| Registered accuracy difference | Estimate (pp) | Paired 95% interval (pp) | Holm-adjusted *p* |
| --- | ---: | ---: | ---: |
| Gateway − random | −0.18 | [−0.88, +0.52] | 1.000 |
| Combined − gateway | −0.11 | [−0.91, +0.69] | 1.000 |
| Combined − handoff | −0.25 | [−0.71, +0.18] | 0.801 |

The bootstrap jointly resamples questions and training seeds 5,000 times. It preserves per-question pairing and recomputes the cost target in each draw. The intervals are pointwise. Holm correction applies to the three registered tests. Five seeds quantify training variation on this worker bank. The primary comparisons resolve an advantage of several points much more clearly than a few tenths of a point. [All contrasts](results/comparisons.csv) · [Per-seed curves](results/estimates.json)

## What the trained router learned

Replaying the worker-informed policies showed why the cost-matched results changed little. The fixed-price update reduced 7B use, and later rescues offset fewer successful early switches. A separate development study tested budget-constrained gateway training and a checkpoint that reads the small worker's internal state. [Training diagnosis and paired comparisons](DIAGNOSIS.md)

- **The gateway is a decision Transformer.** The model is classic English Laya, with 421.4M parameters after adding adapters. Training updated 1,183,745 parameters in the upper four encoder blocks and native option scorer. The warm-up used 3,600 questions and emphasized cases only 7B solved. RL used paired correctness and token costs from a disjoint 1,000-question pool. Each seed took 100 updates of eight questions. Enumerating the two actions gives an exact policy gradient for this finite decision tree. [Training code](train.py) · [Training IDs, losses and parameter changes](results/training.json.gz)
- **RL added little over supervised initialization at this budget.** Gateway RL minus warm-up was +0.08 pp [−0.06, +0.22]. Gateway RL minus continued reward-weighted SFT was +0.09 pp [−0.17, +0.36]. Gateway RL minus sampled, score-centered GRPO was +0.03 pp [−0.10, +0.15]. The GRPO control samples eight actions per question and updates once per group. Its probability-ratio clipping is inactive on that first update. [Objective and controls](train.py)
- **The combined policy used both decision times.** It sent 13.06% of all questions to 7B immediately and another 28.06% after 256 small-worker tokens. Relative to always finishing with 1.5B, those switches rescued 10.57% of all questions and harmed 1.44%. The gateway alone rescued 10.60% and harmed 1.35%. In the full bank, 7B uniquely solved 1,058 questions and 1.5B uniquely solved 133. A hindsight choice could solve 78.64% within the budget. [Per-policy accounting](results/estimates.json)
- **The partial text had an uncertain incremental effect.** Withholding the prefix throughout training and evaluation still lets the controller know the small worker is running. Full minus masked handoff was +0.25 pp [−0.56, +1.10]. Full minus masked combined was +0.17 pp [−0.64, +0.98]. Handoff alone exceeded random switching among eligible cases by +0.61 pp [−0.06, +1.29]. [Secondary controls](ATTRIBUTION.md)
- **The worker representation carried more predictive signal.** E1 A1 reads the small worker's final prompt-token hidden state, fits separate correctness probabilities and ranks by predicted 7B gain. It scored 1.33 pp above gateway RL [0.41, 2.31] and 1.15 pp above cost-matched random [0.48, 1.85]. It requires a small-worker prefill. Laya alone can decide directly from the question text. [Prompt probe](prompt_baseline.py)
- **The cost target requires an operating rule.** Sampling directly from the learned gateway probabilities produced 58.80% accuracy at 1,125.6 units. Blind routing at that cost gave 59.30%. Taking the larger logit gave 56.20% at 863.7 units. The combined stochastic policy scored 60.01% at 1,274.2 units versus 60.51% for blind routing there. [Raw stochastic and greedy decisions](results/estimates.json)

![Control comparisons and entry versus checkpoint delegations](results/gateway-controls.png)

**Figure 2.** The left panel compares learned decisions to supervised, sampled and masked controls. The right panel counts delegations as a share of all questions. [Vector PDF](results/gateway-controls.pdf)

## What changes the interpretation of the original poster?

The earlier 3B/7B ridge gateway gained +0.06 pp [−1.14, +1.43] over random at equal cost. The new experiment changes the controller, uses the handoff section's 1.5B/7B workers and measures all three decision timings on the same questions. The original ridge experiment remains a separate 1,400-question, five-launch study. [Earlier project comparison](../gateway_final/comparison/README.md)

The archived native handoff checkpoint scored **64.29% at 1,771.6 units**. It exceeded its original same-frequency random comparator by +2.25 pp. At its actual cost, its accuracy was −0.27 pp [−1.24, +0.69] relative to blind direct routing with the original worker endpoints. All 1,511 recorded escalations by this selected checkpoint occurred at entry. It had the ability to stop mid-answer, but this checkpoint's observed gain at the same handoff frequency provides no evidence about mid-answer stopping. [Native checkpoint records](https://github.com/alpha9centauri/deeprl10703/blob/603fa98ad40f1af7a1662716fbbc2de5039afb20/handoff-rl/runs/main1/test_final4-lam0.1-ckpt25_math.jsonl)

We also passed questions retained by the new gateway to that historical native policy. At 75% of direct 7B cost, this composition reached 69.66%. Gateway alone reached 69.16%, and blind direct routing reached 69.29%. The composition gained +0.53 pp [+0.02, +1.04] over randomly choosing between the native policy and direct 7B. Its difference from blind direct routing was +0.37 pp [−0.37, +1.14]. This is a secondary comparison against a different pair of available systems. [Composition estimates](results/estimates.json)

## Transfer and live operation

- **GSM8K.** Both datasets contributed training questions. MATH development selected every checkpoint and threshold. On the original 3,473-question GSM8K split, accuracy at 56.5% of direct 7B cost was 89.83% for random, 89.71% for gateway, 89.67% for handoff and 89.61% for combined. Gateway minus random was −0.12 pp [−0.66, +0.39]. Combined minus gateway was −0.11 pp [−0.80, +0.62]. Combined minus handoff was −0.06 pp [−0.29, +0.17]. These secondary intervals use 2,000 paired draws. [GSM8K results](results/gsm8k.json)
- **Live dispatch.** On 64 seeded MATH development questions, the combined policy physically stopped the small worker after up to 256 tokens. It sent nine questions to 7B at entry, restarted 16 at the checkpoint and finished 39 with 1.5B. Live and bank replay chose the same route on 61/64 and agreed on correctness for 63/64. Live accuracy was 45/64 at 1,698.9 units, versus 46/64 at 1,757.4 units in replay. [Live summary](results/live-summary.json) · [Decisions and actual outputs](results/live-audit.json.gz)
- **Controller overhead.** At the matched MATH point, the gateway used one controller call per question, handoff used 0.91 and combined used 1.79. A warm, single-question combined controller on the local RTX 4070 took a median 21.0 ms at entry and 18.7 ms at the checkpoint. Timing includes tokenization and excludes worker generation. Output-token cost alone cannot establish end-to-end latency savings. [Timing audit](results/controller-timing.json)
- **Worker repeatability.** Fresh 1.5B generations and the archived 1.5B reference agreed on correctness for 92.4% of MATH test questions and on exact output length for 39.0%. They had the same aggregate accuracy, 55.13%. All matched policies share the fresh small outcomes and archived 7B outcomes. An independent replay checked 67,500 deterministic policy–question outcomes and all 8,827 eligible prefixes in the primary collection. [Validation](results/validation.json) · [Provenance](results/provenance.json)

## Independent MATH follow-up

After observing the original comparison, we registered a worker-informed policy and selected 3,494 different questions from the MATH training corpus. We excluded every question text in the project's train, development, test and canonical MATH-500 sets. We fixed the population before collecting worker outcomes, then froze the policies and operating rules before scoring those outcomes. Level 5 accounts for 35.5% of this new population and 26.4% of the original test. The comparison across controller designs below uses the same fresh outputs for every column. [Follow-up protocol](FOLLOWUP.md) · [Question provenance](results/followup-source.json) · [Development freeze](results/worker-freeze.json)

| Decision time | Original Laya RL (%) | Worker probe alone (%) | Worker probe + Laya RL (%) |
| --- | ---: | ---: | ---: |
| Gateway | 65.28 | 67.66 | 67.39 |
| Handoff at 256 tokens | 65.31 | 66.79 | 66.71 |
| Gateway and handoff | 65.66 | 67.65 | 67.37 |

All cells use **1,847.7 weighted output tokens per question**. Blind routing scored 65.22%. Direct 1.5B scored 56.53% at 647.2 units and direct 7B scored 75.53% at 3,270.3 units. The probe was fit on the 2,000 MATH warm-up questions. The learned variant starts from its score and trains a Laya correction on the original, disjoint RL pool. All five seeds and the fixed 100-update schedule are included. [Policy and training implementation](worker_aware.py) · [Per-seed estimates](results/worker-estimates.json)

| Registered follow-up contrast | Difference (pp) | Paired 95% interval (pp) | Holm-adjusted *p* |
| --- | ---: | ---: | ---: |
| Worker-informed gateway − random | +2.16 | [+1.44, +2.90] | 0.0012 |
| Combined − worker-informed gateway | −0.02 | [−0.38, +0.33] | 0.923 |
| Combined − worker-informed handoff | +0.66 | [+0.25, +1.06] | 0.0024 |

Allowing an entry decision helped a system otherwise forced to start small. Allowing reconsideration after a worker-informed gateway gave a difference close to zero. The combined policy sent 33.04% of questions to 7B at entry and another 4.73% at the checkpoint. The gateway alone sent 37.86% at entry. The worker-informed gateway gained 2.11 pp [1.27, 2.99] over the original Laya gateway on the same fresh questions. The fixed supervised probe gained 2.43 pp [1.69, 3.14] over blind routing. Its accuracy supports a worker-representation effect. The added RL correction has an interval spanning zero. The worker-informed policies require the small worker's prompt prefill, and the residual requires reference and updated Laya scores. These extra operations are outside the output-token budget. [Held-out scores and worker endpoints](results/worker-predictions.npz) · [Replay data](results/followup-outputs.tar.gz)

![Within-study accuracy differences for the original and disjoint MATH evaluations](results/poster-summary.png)

**Figure 3.** Within-population accuracy differences at 56.5% of each population's direct 7B output cost. The left panel uses the original Laya policies. The right panel uses the worker-informed policies. The final row on the right compares RL with its unmodified supervised prior. Bars show paired 95% intervals. [Vector poster figure](results/poster-summary.pdf)

## Compute

Modal metered **$2.90** across the five project apps. The workspace showed **$0.00 billed** after credits and allowances. All five apps stopped with zero running containers. The local RTX 4070 handled policy training and evaluation. [Modal receipt](results/billing.json)
