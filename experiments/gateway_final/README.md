# MATH gateway experiment

The three-page protocol in [plan.pdf](plan.pdf) defines the two candidates, the cost rule, the development screen, and the held-out claims. The spend ceiling for this execution is $50. Use at most $20 in conservative compute reservations before test. Reserve at least $25 for final evaluation and retain $5 for overhead and delayed billing.

## Reproduce the setup

Run commands from the repository root with Python 3.11.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r experiments/gateway_final/local-requirements.lock
.venv/bin/python experiments/gateway_final/protocol.py
export MODAL_PROFILE=gateway-course
```

The named profile must have access to the workspace that holds the course credits. Credentials stay in the local Modal configuration. Model downloads use public Qwen repositories pinned in `protocol.py`.

The archived baseline analysis reads all 1,500 development questions. Its JSON contains the source hashes, paired correctness counts, and analytic blind-mixture accuracies. These are historical standalone generations.

## Collect branches

```sh
.venv/bin/python experiments/gateway_final/collect.py --split train --block 0 --count 100 --shard 50 --restart --minutes 30
```

The runner sends only questions and generated prefixes to the GPU workers. Each launch has a wall-time reservation. GPU type, revision, decoding and question IDs appear in each run manifest. Each compressed shard retains generated token IDs, output text, resource information and timing. Prefix shards also retain the log-probability of each chosen token. A restart discards the prefix text but incurs its full cost.

The runner reuses completed shards only within the same run settings. It terminates the attached Modal app on exit. An interrupted launch keeps its full reservation until someone reconciles the bill. Billing reservations are upper estimates. Actual Modal billing records take precedence for reporting.

Fresh blocks shuffle batch order independently. Train and dev ID files are nested, stratified samples from the committed splits. Each run directory includes its selected IDs and source hashes. The test set stays sealed until policy selection and power analysis are complete.
