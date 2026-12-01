# RL cooperation experiments

Cady's RL experiments on learned handoffs, kept self-contained: own code, own Python
environment, own Modal app and volume. The research questions and the order of the
experiments are in `RL_RESEARCH_PROGRAM.md` at the repo root.

The only thing read from outside this folder is the frozen Week 5 data in `data/splits/`.
The prompt, generation settings and scorer in `common.py` are copies of the repository's,
kept identical so every result here is judged the same way as every earlier one.

## Layout

```
common.py          settings, prompt, scorer (vendored, see its docstring)
requirements.txt   the local environment, pinned to the project's scoring versions
prereg/            preregistrations, committed before the data they predict exists
e1/                E1: the handoff decision with the model frozen
  generate.py      Modal: 1.5B and 7B answers, logprobs, question hidden states
  env.py           the cached environment, an exact MDP for a frozen 1.5B
  policies.py      A1-A3 at the start, S1-S4 stopping
  run.py           score, fit on train, select on dev, test once, run the tests
tests/             unit tests for the environment's accounting
data/              generations pulled from Modal (gitignored, regenerable)
results/<tag>/     tables and test results for one data tag
```

## Setup

```bash
cd experiments/rl_cooperation
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest discover -s tests -q
```

Modal uses the token in `~/.modal.toml`.

## E1

```bash
.venv/bin/modal run --detach e1/generate.py --tag full
.venv/bin/modal volume get rl-coop-e1 full data/ --force
.venv/bin/python e1/run.py --tag full
```

`--limit 8 --tag smoke --splits dev` on the first command checks shapes for a few cents
before the real run.

## Rules

- **Predictions before data.** Each experiment's preregistration is committed before its
  data is generated. `prereg/PREREG_E1.md` went in at `89e5b01`, before any E1 generation.
- **Train fits, dev selects, test is touched once.**
- **Seeds for anything stochastic**, reported across seeds and not just at the best one.
- **Only `results/full/` is a result.** Other tags are smoke tests and dry runs, and are
  not committed.
