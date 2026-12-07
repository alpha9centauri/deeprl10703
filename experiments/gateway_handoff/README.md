# Gateway and handoff with a trained Laya policy

This study tests three decision policies on the project's original MATH handoff split. One policy acts before generation. One acts after 256 tokens. The third policy can act at both times. The workers are Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct.

[Results](RESULTS.md) · [Research note](paper.pdf) · [Protocol](PROTOCOL.md) · [Secondary controls](ATTRIBUTION.md)

The worker-informed follow-up uses a separate 3,494-question MATH population. It tests an RL-trained Laya correction to a frozen 1.5B prompt probe and compares it with the unmodified probe. [Follow-up design](FOLLOWUP.md)

The training diagnosis replays both published policies and tests two changes on development. [Reward, routing decisions, and development pilots](DIAGNOSIS.md)

The diverse-training study adds 5,000 RL questions and measures the small worker's hidden states and token surprisal while it generates. The primary Numina holdout compares gateway, handoff and combined routing at equal cost. [Study results](DIVERSE_RESULTS.md) · [Worker-state figure](results/diversity/worker-state-signals.pdf) · [Reproduce the study](#reproduce-the-diverse-rl-study)

## Reproduce the analysis

Start in the repository root. The held-out archive contains the aligned worker outcomes, original native handoff outcomes and decision scores for every selected model. The archive uses the question order in `data/splits/math_test.jsonl`. The analysis uses NumPy and Matplotlib.

```sh
study=experiments/gateway_handoff
python -m venv .analysis-env
.analysis-env/bin/pip install numpy==2.3.5 matplotlib==3.11.2
OPENBLAS_NUM_THREADS=4 .analysis-env/bin/python "$study/analyze.py"
.analysis-env/bin/python "$study/figures.py"
.analysis-env/bin/python "$study/tables.py"
.analysis-env/bin/python "$study/transfer.py"
.analysis-env/bin/python "$study/worker_analysis.py"
```

## Reproduce training

Use Python 3.11 and a CUDA GPU with BF16 support. The original local GPU was an RTX 4070 with 12 GiB. Use separate environments for the decision model and the worker generator. The published raw outputs let you repeat training without a Modal invocation.

```sh
study=experiments/gateway_handoff
bank=runs/gateway-handoff
git fetch origin handoff-rl-results
mkdir -p "$bank"
tar -xzf "$study/results/worker-outputs.tar.gz" -C "$bank"
uv venv --python 3.11 .policy-env
uv pip install --python .policy-env/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .policy-env/bin/python -r "$study/requirements-policy.txt"
uv pip install --python .policy-env/bin/python --no-deps laya==0.4.35
.policy-env/bin/python -c 'from huggingface_hub import snapshot_download as get; get("convaiinnovations/laya", revision="ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"); get("Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")'
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
.policy-env/bin/python "$study/laya_policy.py" --splits train dev
.policy-env/bin/python "$study/prompt_baseline.py" --splits train dev
.policy-env/bin/python "$study/train.py"
```

Each seed writes its optimizer measurements, sampled question IDs, checkpoints and development scores under `runs/gateway-handoff`. Checkpoint files contain the trained scorer and eight low-rank matrices. Load a checkpoint with `Policy.adapt(seed)` and `train.restore`. The published freeze records the selected step and SHA-256 for each seed.

To use a trained policy on a question, run `.policy-env/bin/python "$study/route.py" --arm combined --question 'What is the sum of the first ten squares?'`. If the small worker is still running after 256 tokens, pass the same question and `--prefix-ids prefix.json`. The file must contain the first 256 emitted Qwen token IDs. The command returns the fixed-threshold action and its score.

`freeze.py` refuses to overwrite a completed development freeze. To repeat checkpoint selection, use a separate copy of the study and an empty results directory in that copy. Run `freeze.py`, commit its output, then run the following commands. The evaluator checks the committed freeze and checkpoint hashes before scoring. To review the original analysis directly, use the held-out archive above.

```sh
.policy-env/bin/python "$study/laya_policy.py" --splits test
.policy-env/bin/python "$study/prompt_baseline.py" --splits test
.policy-env/bin/python "$study/evaluate.py"
.policy-env/bin/python "$study/analyze.py"
.policy-env/bin/python "$study/figures.py"
.policy-env/bin/python "$study/timing.py"
```

## Data and cost

- `results/worker-outputs.tar.gz` contains 132 compressed worker batches and the train, development and test outcome banks. The small worker's full completion and its first 256 token IDs come from the same call. The original project supplies the direct 7B test scores and the native handoff trajectories. [Original handoff archive](https://github.com/alpha9centauri/deeprl10703/tree/603fa98ad40f1af7a1662716fbbc2de5039afb20/handoff-rl)
- `results/freeze.json` contains the development thresholds and selection hashes. `results/predictions.npz` contains one row per test question. For each trained policy it stores an array of shape (training seeds, questions, 2). The columns are entry and checkpoint logit differences. The outcome columns are small correctness, large correctness, small tokens and large tokens. The native columns are correctness, weighted cost, any handoff and immediate handoff.
- `results/training.json.gz` records sampled training IDs, gradient norms, losses and parameter changes. `results/provenance.json` gives hashes for the worker shards, banks and held-out predictions. `results/estimates.json` includes operating curves, deployment points, per-seed measurements and paired intervals.
- To regenerate fresh worker outputs, use `collect.py` in a separate environment with Modal 1.6.4 and NumPy. It launches bounded A10 and L40S calls, stores completed batches locally, and requires a confirmed remaining credit balance. Use `data.py train`, `data.py dev` and `data.py test` to score and assemble the banks with the repository's math-verify parser. Greedy worker generation can vary with batching and hardware.

## Transfer, live audit and worker-informed follow-up

- The GSM8K transfer uses `results/transfer-outputs.tar.gz` and the original MATH thresholds. `transfer.py --score` runs the trained policies. `transfer.py` alone reads the stored predictions and reproduces the estimates.
- The 64-question deployment audit uses `live_workers.py` to run 1.5B for at most 256 tokens, consult the trained Laya model, and dispatch only the selected completion. `results/live-audit.json.gz` contains all routes, emitted prefixes, answers and costs.
- The independent MATH follow-up uses `results/followup-questions.json.gz` and `results/followup-outputs.tar.gz`. Extract the latter into `runs/gateway-handoff`. Run `worker_aware.py fit` in a reproduction checkout before opening the new outcomes. It learns a correction to the worker-specific prior from the original training bank. Once the follow-up freeze is committed, use `prompt_baseline.py --splits fresh`, `laya_policy.py --splits fresh --stages entry late`, `worker_aware.py score` and `worker_analysis.py`. The archived numerical probe in `results/worker-probe.npz` reproduces the development prior from its exported coefficients.
- To run a worker-informed checkpoint, extract its local adapter bundle into `runs/gateway-handoff`. Run `worker_route.py --arm gateway --question 'What is the sum of the first ten squares?'` in the policy environment. The command can reuse an existing 1.5B prefill through `--prompt-state`. Each bundle uses the public Laya base. Training reproduces the scorer and adapter files locally.

## Reproduce the training diagnostics

To reproduce the diagnostic tables from committed scores, run `training_audit.py`, `pilot_analysis.py`, and `checkpoint_pilot.py` in the policy environment. Run `figures.py` to rebuild the figures. To repeat the fits, use the original local banks, checkpoints, and activations. Run `audit_scores.py`, `budget_pilot.py`, `checkpoint_features.py`, and `checkpoint_pilot.py --fit` in that order. Checkpoint feature extraction uses the small worker's archived token IDs. All four programs use local compute.

## Reproduce the diverse-RL study

The diverse-RL study compares the historical handoff sampling mix, an expanded pool, enrichment of all four paired correctness outcomes, and importance correction. It also compares three representations at token 256. [Study design](DIVERSITY_PROTOCOL.md)

Run these commands in the policy environment from the repository root. The released scores and projected worker states support all four bootstrap evaluations and correctness probes on CPU.

```sh
study=experiments/gateway_handoff
bank=runs/gateway-handoff
mkdir -p "$bank"
tar -xzf "$study/results/diversity/worker-states.tar.gz" -C "$bank"
OPENBLAS_NUM_THREADS=4 python "$study/mix_analysis.py" evaluate
OPENBLAS_NUM_THREADS=4 python "$study/mix_probes.py" evaluate
python "$study/mix_outputs.py" box-sensitivity
python "$study/mix_outputs.py" report
```

To reconstruct the released seed's decisions from the recorded question and first 256 token IDs, load the pinned public Qwen and Laya models in the GPU policy environment. The following archives include the worker generations, warm starting checkpoints for five seeds, and trained enriched actors for seed 6101. The `comparison-actors-6101.tar.gz` archive supplies that seed's historical, uniform-expanded and importance-corrected actors. The score archives contain predictions from all 60 fitted actors.

```sh
for name in worker-outputs warm-adapters enriched-actors-6101; do
  tar -xzf "$study/results/diversity/$name.tar.gz" -C "$bank"
done
python "$study/mix_state_replay.py"
```

For a new training run, use a separate checkout at the parent of the commit that added `results/diversity/freeze.json`. Extract the original and diverse worker-output archives and the five warm adapters into `runs/gateway-handoff` there. The experiment fit the two historical recipes on the original pool and the three expanded recipes on the larger pool. The feature extractor reads each small worker's recorded token IDs.

```sh
python "$study/mix_features.py" entry train dev mixtrain mixdev
python "$study/mix_features.py" late train dev mixtrain mixdev
python "$study/mix_native.py" --fit train dev mixtrain mixdev
python "$study/mix_probes.py" fit
python "$study/mix_train.py" fit --recipes historical historical_enriched
python "$study/mix_train.py" fit --recipes expanded enriched corrected
python "$study/mix_train.py" score --splits dev mixdev
python "$study/mix_analysis.py" freeze
```

Commit the generated freeze and development scores in the reproduction checkout. The evaluator checks the committed freeze, actor weights, supervised reference weights, and question manifest. Extract the original MATH, GSM8K transfer, and new worker-output archives into the same run directory. Then score the four evaluation populations.

```sh
python "$study/mix_features.py" entry mixtest reserve test transfer
python "$study/mix_features.py" late mixtest reserve test transfer
python "$study/mix_native.py" mixtest reserve test transfer
python "$study/mix_train.py" score --splits mixtest reserve test transfer
OPENBLAS_NUM_THREADS=4 python "$study/mix_analysis.py" evaluate
OPENBLAS_NUM_THREADS=4 python "$study/mix_probes.py" evaluate
python "$study/mix_outputs.py" report
```

## Compile the paper

The figures are standalone vector PDFs. The paper uses the official ICML 2026 preprint style. Use TeX Live and `latexmk`. [ICML author instructions](https://icml.cc/Conferences/2026/AuthorInstructions)

```sh
build_dir=$(mktemp -d)
curl -fsSL https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip -o "$build_dir/style.zip"
echo "8b29290f5828e176debb57ea9cc00252502973d55ea561a2f18a7f0a326bfc6c  $build_dir/style.zip" | sha256sum -c -
unzip -q "$build_dir/style.zip" icml2026.sty -d "$build_dir"
(cd experiments/gateway_handoff && TEXINPUTS="$build_dir:" SOURCE_DATE_EPOCH=1796616000 latexmk -pdf -halt-on-error -outdir="$build_dir" paper.tex)
cp "$build_dir/paper.pdf" experiments/gateway_handoff/paper.pdf
```
