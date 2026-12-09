# Who Should Answer? Learning to Allocate Compute Between LLMs

Code, preregistrations and results for our 10-703 (Deep Reinforcement Learning, Fall 2026) project
by Varun Chandra, Cady He and Connor Carpenter.

A small model ([Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)) and a
large one ([Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)) answer math
questions. We ask when a question, or a partial solution, should go to the large model, and
whether reinforcement learning can learn that decision at a cost that pays off.

- **RQ1.** Does a learned decision policy improve routing, and does RL improve on supervised learning?
- **RQ2.** Can GRPO teach the small model to delegate when the cost is justified?
- **RQ3.** What limits learned delegation: the optimizer, the information available, or the partner?

## Where each result lives

The work spans three branches. `main` holds the shared protocol and RQ1; the other two hold RQ2
and RQ3. Every experiment folder has its own README with setup and commands.

| Paper | Branch | Folder | Write-up |
|---|---|---|---|
| Splits, scoring, cost rule | `main` | [`prereg/`](prereg/), [`data/splits/`](data/splits/), [`scripts/`](scripts/) | [`prereg/PROTOCOL.md`](prereg/PROTOCOL.md) |
| RQ1: worker-state router (Table 1, Figure 2) | `main` | [`experiments/worker_state_router/`](experiments/worker_state_router/) | [README](experiments/worker_state_router/README.md) |
| RQ2: supervised warm-up R-immediate, restart test | `handoff-rl-results` | [`handoff-rl/`][varun] | [`HANDOVER.md`][handover] |
| RQ2: the 39 GRPO runs (W_R, W_S, W_0 warm-ups; E2, E4a, E5, E6a) | `rl-cooperation` | [`experiments/rl_cooperation/deep/`][deep] | [`DEEP_LOG.md`][deeplog] |
| RQ3A: cached environment, optimal stopping, oracle (Table 6, Figure 3) | `rl-cooperation` | [`experiments/rl_cooperation/e1/`][e1] | [`E1_RESULTS.md`][e1res] |
| RQ3B: hidden-state probes | `rl-cooperation` | [`experiments/rl_cooperation/probe/`][probe] | [`PROBE_RESULTS.md`][probes] |
| RQ3B: restart, continue or draft takeover (Table 5) | `rl-cooperation` | [`experiments/rl_cooperation/e3/`][e3] | [`E3_RESULTS.md`][e3res] |
| RQ3C: partner comparison (Figure 4) | `rl-cooperation` | [`experiments/rl_cooperation/partners/`][partners] | [`PARTNERS_RESULTS.md`][partnersres] |

Preregistrations for RQ2 and RQ3 are in [`experiments/rl_cooperation/prereg/`][prereg]
(`PREREG_DEEP.md`, `PREREG_E1.md`, `PREREG_PROBE.md`, `PREREG_PARTNERS.md`). The earlier handoff
phases have one `PREREG_*.md` each in [`handoff-rl/`][varun]. Each was committed before the
data it predicts existed.

## Headline results

All on MATH test at λ = 0.3 unless noted. Brackets are 95% intervals.

| Question | Result | Source |
|---|---|---|
| RQ1 | The RL gateway beats equal-cost random routing by +2.35 pp [1.66, 3.04] on MATH, and by +1.24 to +2.70 pp across the four evaluation sets. RL and supervised policies are close. | [`contrasts.csv`](experiments/worker_state_router/results/contrasts.csv) |
| RQ2 | In none of the 36 GRPO runs that allow delegation does the model learn sustained, substantial handoff. The handoff action fades as training proceeds. | [`deep_checkpoints.csv`][deepcsv] |
| RQ3A | With both models frozen, optimal stopping gains +1.08 reward points [0.32, 1.86] over never handing off. The hindsight oracle gains +16.8. | [`E1_RESULTS.md`][e1res] |
| RQ3B | Probes predict the small model's own failure well (AUROC 0.842 before generating) but whether the large model can rescue it poorly (0.645). On failed attempts, the 7B restarting from the question beats continuing the prefix by +18.8 points [15.2, 22.4]. | [`PROBE_RESULTS.md`][probes], [`E3_RESULTS.md`][e3res] |
| RQ3C | A Python-writing partner, whose failures correlate least with the 1.5B's (φ = 0.35), gains +4.8 pp accuracy over equal-cost random; the 7B (φ = 0.51) gains +1.6. | [`PARTNERS_RESULTS.md`][partnersres] |

## Setup

Model weights download from Hugging Face on first use. Generation and training ran on
[Modal](https://modal.com) (A100-80GB for GRPO, L40S for warm-ups and evaluation); the analyses
run on CPU.

**RQ1 tables and figure (CPU, from the committed inputs on `main`):**

```bash
pip install -r requirements.txt
python experiments/worker_state_router/evaluate.py
python experiments/worker_state_router/figure.py
```

Inference and refitting need a CUDA GPU and the pinned Laya and PyTorch versions; see the
[RQ1 README](experiments/worker_state_router/README.md#reproduce-the-results).

**RQ2 and RQ3 (on `rl-cooperation`):** the folder has its own pinned environment.

```bash
git checkout rl-cooperation
cd experiments/rl_cooperation
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest discover -s tests -q
```

Generations and hidden states live on Modal volumes, not in git. Each script's docstring gives
the commands to generate them and pull them into `data/`. The main entry points:

```bash
.venv/bin/modal run --detach e1/generate.py          # 1.5B and 7B answers, cached environment
.venv/bin/python e1/run.py --tag full                # RQ3A
.venv/bin/modal run deep/modal_train.py::warmups     # W_R, W_S, W_0
.venv/bin/modal run deep/modal_train.py::wave1 --lr 2e-5   # all 39 GRPO runs
.venv/bin/python deep/wave1_tests.py                 # RQ2 tests
.venv/bin/python probe/analyze.py                    # RQ3B probes
.venv/bin/python e3/analyze.py --tag full            # RQ3B takeover
.venv/bin/python partners/analyze.py                 # RQ3C
```

The committed tables in `results/full/` are the outputs these produced; the analyses can be
checked against them without rerunning any model.

## Conventions

- **Cost.** One 1.5B output token costs 1 and one 7B token costs 5. Tokens the small model spent
  before a handoff still count.
- **Reward (RQ2, RQ3).** `1[correct] − λ · cost / 3,101`, where 3,101 is the 7B's mean weighted
  cost on MATH train. λ = 0.3 is primary; 0.1 and 1.0 are also run.
- **Splits.** Train fits, dev selects, test is used once. MATH test is the 4,500 MATH test
  questions outside MATH-500. The GSM8K evaluation set (3,473 questions) is drawn from the GSM8K
  train split and is disjoint from the canonical 1,319-question test set.
- **Baselines.** Every policy is compared with random routing at the same cost or the same
  handoff rate.

## A known bug in earlier GRPO runs

The first GRPO runs did not pass the sampler's log-probabilities to TRL, so TRL's
importance-sampling correction weighted each completion by its own probability and short
handoff completions dominated the gradient. The fix is
[`0a802be`](https://github.com/alpha9centauri/deeprl10703/commit/0a802be) on `fix-rollout-logprobs`
and [`0d29a64`](https://github.com/alpha9centauri/deeprl10703/commit/0d29a64) on
`handoff-rl-results`, which adds a regression test in `handoff-rl/tests/test_rollout_logprobs.py`.
The paper reports only runs made after the fix. [`HANDOVER.md` §5][handover] lists the affected
runs.

## Other branches

| Branch | Contents |
|---|---|
| `feat/gateway-handoff-rl` | The full RQ1 study: all five RL recipes, the NuminaMath selection and earlier gateway results |
| `feat/gateway-checkpoint-experiment` | Comparison of the gateway with the learned handoff experiments |
| `fix-rollout-logprobs` | The log-probability fix for the restart-mode rollout |
| `week5-split-protocol`, `week5-modal-gen`, `merge-week2-handoff-package` | Earlier weeks: the split protocol, Modal generation, the Week 2 handoff package |

The weekly lab notes, earlier baselines and the 3B gateway setup that used to be this README
are in [`LAB_NOTES.md`](LAB_NOTES.md).

[varun]: https://github.com/alpha9centauri/deeprl10703/tree/handoff-rl-results/handoff-rl
[handover]: https://github.com/alpha9centauri/deeprl10703/blob/handoff-rl-results/handoff-rl/HANDOVER.md
[prereg]: https://github.com/alpha9centauri/deeprl10703/tree/rl-cooperation/experiments/rl_cooperation/prereg
[deep]: https://github.com/alpha9centauri/deeprl10703/tree/rl-cooperation/experiments/rl_cooperation/deep
[deeplog]: https://github.com/alpha9centauri/deeprl10703/blob/rl-cooperation/experiments/rl_cooperation/results/full/DEEP_LOG.md
[deepcsv]: https://github.com/alpha9centauri/deeprl10703/blob/rl-cooperation/experiments/rl_cooperation/results/full/deep_checkpoints.csv
[e1]: https://github.com/alpha9centauri/deeprl10703/tree/rl-cooperation/experiments/rl_cooperation/e1
[e1res]: https://github.com/alpha9centauri/deeprl10703/blob/rl-cooperation/experiments/rl_cooperation/results/full/E1_RESULTS.md
[probe]: https://github.com/alpha9centauri/deeprl10703/tree/rl-cooperation/experiments/rl_cooperation/probe
[probes]: https://github.com/alpha9centauri/deeprl10703/blob/rl-cooperation/experiments/rl_cooperation/results/full/PROBE_RESULTS.md
[e3]: https://github.com/alpha9centauri/deeprl10703/tree/rl-cooperation/experiments/rl_cooperation/e3
[e3res]: https://github.com/alpha9centauri/deeprl10703/blob/rl-cooperation/experiments/rl_cooperation/results/full/E3_RESULTS.md
[partners]: https://github.com/alpha9centauri/deeprl10703/tree/rl-cooperation/experiments/rl_cooperation/partners
[partnersres]: https://github.com/alpha9centauri/deeprl10703/blob/rl-cooperation/experiments/rl_cooperation/results/full/PARTNERS_RESULTS.md
