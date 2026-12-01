# MATH gateway experiment

The three-page protocol in [plan.pdf](plan.pdf) defines the two candidates, the cost rule, the development screen, and the held-out claims. The spend ceiling for this execution is $50. Use at most $20 in conservative compute reservations before test. Reserve at least $25 for final evaluation and retain $5 for overhead and delayed billing.

The [experiment results](RESULTS.md) include the frozen policy, the development figure, and the held-out design.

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

Run `.venv/bin/python experiments/gateway_final/audit_prefix.py` to check the archived 3B output at token 256. Of 1,500 answers, 1,400 extended past the checkpoint. All 1,400 prefixes matched the archived text and survived encoding and decoding with the pinned 7B tokenizer. The [audit record](artifacts/archived-prefix-audit.json) includes the input hashes and tokenizer versions.

## Execution status on November 29, 2026 (UTC)

The 100-question training pilot built the Modal image. Modal rejected the first GPU allocation because the workspace required a payment method. The app stopped with zero generations. Its [billing snapshot](artifacts/accounting/ap-Rk4pkthxQUdvZ1uxjWM08T-billing-snapshot.txt) records $0.00493 in resource usage and zero billed dollars at the time of the check. The collection command below resumes this pilot after the workspace gains GPU access. Training, development selection and held-out evaluation are pending.

## Collect branches

```sh
.venv/bin/python experiments/gateway_final/collect.py --split train --block 0 --count 100 --shard 50 --restart --minutes 30
```

The runner sends only questions and generated prefixes to the GPU workers. Each launch has a wall-time reservation. GPU type, revision, decoding and question IDs appear in each run manifest. Each compressed shard retains generated token IDs, output text, resource information and timing. Prefix shards also retain the log-probability of each chosen token. A restart discards the prefix text but incurs its full cost.

The runner reuses completed shards only within the same run settings. It terminates the attached Modal app on exit. An interrupted launch keeps its full reservation until someone reconciles the bill. Billing reservations are upper estimates. Actual Modal billing records take precedence for reporting.

Fresh blocks shuffle batch order independently. Train and dev ID files are nested, stratified samples from the committed splits. Each run directory includes its selected IDs and source hashes. The test set stays sealed until policy selection and power analysis are complete.

## Score, select and confirm

Score each complete train or dev bank with `score_branches.py RUN_DIRECTORY`. It records paired outcomes, output-token cost, early final answers and the accuracy ceiling at 80% of 7B cost. The ceiling uses only stay and switch outcomes from a shared prefix.

Run the development screen after collecting the first 300 registered development questions. Enable the restart arm for the first 100 questions only.

```sh
exp=experiments/gateway_final
.venv/bin/python "$exp/score_branches.py" --dev-screen "$exp/artifacts/runs/dev-b00/0000-0100" "$exp/artifacts/runs/dev-b00/0100-0300"
```

`artifacts/dev-screen.json` records the paired ceiling, its interval, and the continuation versus restart results for eligible questions. Check the number of infeasible bootstrap draws before choosing which policy families to train.

Give `policies.py` disjoint train and dev run directories. Choose `--family AB` if the development ceiling passes the feasibility screen. Otherwise choose `--family A`. Its freeze directory records fitted estimators, hashes, all development operating points, the selected policy and its quality qualification.

After sizing the evaluation, run `confirm.py lock` with the final sample size, block count, audit size and power/cost rationale. Commit the frozen design before running `confirm.py run`. Each block runs the chosen policy and direct references. The audit includes fresh actions for matched controls. Run `report.py FREEZE_DIRECTORY` only after all scheduled blocks finish. It calculates paired quality and cost intervals over shared questions and launches.

Use `precision.py FREEZE --pilot BANK --repeat BANK --counts N ...` to compare sample sizes before locking the design. It estimates question variation from development outcomes and launch variation from the two pilot runs. The simulation includes scenarios with twice the estimated launch variation because two runs give little precision.

Run `price_design.py FREEZE --banks BANK ... --rates RATES_JSON --counts N ... --audit A` before selecting the test size. Choose calibration banks with the planned shard size. The price table separates projected compute costs from launch reservations.

Each confirmation block repeats the frozen policy and direct 7B on the first 32 audit IDs, or all audit IDs if fewer. The report compares the fresh policy outputs with replay and records matched generation time. Model startup times appear separately.

Each launch records all routing decisions before it starts the two GPU queues. The A10 and L40S then run concurrently, with one active batch per worker. The spend reservation covers both GPUs and their CPU and memory limits for the full launch duration.

Run `figures.py FREEZE` to draw the development results. Run it again after confirmation to draw the per-block results and pooled intervals.

Run `audit_bank.py BANK --output PATH` after scoring. Add `--repeat BANK` to compare the same questions across two launch blocks. The audit checks token limits and ID coverage and reports generation time, model loads, and scoring notes.

Use `billing.py --output PATH` with the course workspace profile to capture the latest Modal billing data. Use `--app-id ID` to include an active launch. Each snapshot records project resource costs and the workspace bill for each month of the experiment. Modal can post usage after an app stops.

Save billing snapshots in `artifacts/billing/`. Between launches, use `reconcile.py` to update closed reservations. A reduction requires two matching resource reports at least ten minutes apart, both observed at least ten minutes after shutdown. The updated estimate retains the greater of 20% or $0.05 above observed usage. Each new launch still reserves its full compute estimate.

Run the local analysis checks with `.venv/bin/python -m unittest discover -s experiments/gateway_final -v`.
