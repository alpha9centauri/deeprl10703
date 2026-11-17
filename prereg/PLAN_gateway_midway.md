# Draft plan for experiment 2 Gateway routing

Prepared for Connor and the AMC group on November 17, 2026. This is a proposed
midway experiment, not a frozen preregistration or a report of new results.

Build a separate, frozen decision model that selects which Qwen worker generates
the next part of a solution. Use Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct and
Qwen2.5-7B-Instruct. Compare the gateway with the group's prompted self-routing
approach under the same question set and resource rules. Start with inference
only on the available single 24 GB GPU. Joint RL follows after this comparison.

## What the group agreed

The supplied chat establishes the following scope. Times below are those shown
in the export. The analysis assumes no timezone conversion.

| Evidence | Meaning for this experiment |
|---|---|
| Connor, October 23 at 2:12 p.m.; Connor and Cady at 2:38–2:39 p.m. | The long-term idea is a separate controller and roughly three differently sized workers, jointly trained to collaborate on partial solutions and outperform a larger standalone model under a compute budget. |
| Connor, November 16 at 11:18–11:19 p.m. | Connor proposed routing at the beginning and again at checkpoints so another worker can continue the response. The checkpoint contract remains open. |
| Connor, November 17 at 2:45 p.m.; Cady and Varun at 2:46 p.m. | For midway, compare (1) prompting the small worker to route itself with (2) an existing decision model in a separate gateway. |
| Varun at 2:46 p.m.; Connor at 2:48 p.m. | Varun owns (1) and reports having code started. Connor owns (2). |
| Connor at 2:48 p.m.; Cady at 2:49 p.m. | Add 3B between the existing 1.5B and 7B workers. Cady supports this and offers runs or report drafting. Her assignment remains open. |

The group has not selected the gateway checkpoint, checkpoint frequency, budget
definition or exact stopping contract. The values below fill those gaps for a
small first experiment. They are proposed choices, not decisions attributed to
the chat.

Connor's argument is that a specialized controller can make cheap decisions.
Varun's concern is the extra work of routing and switching models. Both are
plausible: controller inference, repeatedly reading the prefix, and moving worker
weights are different costs. The chat's roughly 20 ms controller latency is a
hypothesis to measure. Neither this baseline nor adding a third worker establishes
the benefit of joint RL.

## Research questions and comparisons

The primary question compares a frozen gateway with prompted self-routing on
accuracy and resource use. Both systems use the same workers and weighted
output-token cap. For example, a 2,048-unit cap allows at most 409 large-worker
tokens. The experiment measures budgeted completion rather than unrestricted
answer accuracy.
Two secondary comparisons ask whether adding 3B helps and whether revisiting a
routing decision helps. A negative result is useful if it identifies which part
fails: routing choices, continuation quality, the value of 3B, or overhead.

| Condition | Workers | Decisions | Purpose |
|---|---|---|---|
| Always small, always medium, always large | One worker each | Fixed | Three accuracy and cost endpoints. |
| Blind mixture | Small/large and small/medium/large | Choose once, independently of the question | A control for what model mixing buys without a decision model. |
| Self route 2 | Small/large | Varun's prompted routing | Group experiment (1). |
| Gateway 2 | Small/large | Same opportunities and restrictions as Self route 2 | Compare the two routing systems. |
| Gateway 3 | Small/medium/large | At the start and each checkpoint | Main experiment (2). |
| Gateway 3 initial only | Small/medium/large | At the start only | Isolate the value of later routing decisions. |

To measure the effect of 3B, keep Gateway 2 and Gateway 3 identical except for the
medium option. Check Varun's restrictions on the first worker, escalation direction
and decision opportunities. If those restrictions differ, run a matched Gateway 2
variant. Keep that result separate from
the unrestricted gateway. If needed, run an unrestricted Gateway 2 as well so
the 2-versus-3 comparison still changes only the roster.

If Self route 3 is ready, it is the best direct comparison with Gateway 3. Until
then, do not attribute a Gateway 3 versus Self route 2 difference to the controller
design. These comparisons estimate effects for the chosen checkpoints and
prompts. They do not isolate architecture from model capability or training data.

For the matched comparison, every emitted worker token, including routing
markers, advances both the cost counter and the 256-token checkpoint clock.
Execute decisions only at the shared boundary. If Varun's native self-router
cannot use these boundaries, preserve its behavior as a separate system comparison.
Disclose any earlier delegation and other differences in timing.
Do not emulate native self-routing by adding an unreported second LLM call.

## Workers and the decision model

| Role | Checkpoint | Treatment |
|---|---|---|
| Small | `Qwen/Qwen2.5-1.5B-Instruct` | Frozen worker; same family as existing runs. |
| Medium | `Qwen/Qwen2.5-3B-Instruct` | Frozen additional worker. |
| Large | `Qwen/Qwen2.5-7B-Instruct` | Frozen worker and strongest standalone reference in this roster. |
| Gateway candidate | `convaiinnovations/laya-multilingual` | Frozen typed-choice decision model; run on CPU initially. |

Laya-multilingual is a concrete local candidate for the requested System 1
baseline. Its model card specifies a 322M encoder with a decision head, dynamic
choice labels, and a context limit up to 8,192 tokens. Load this
checkpoint directly rather than allowing an SDK language router to select a
different model. Set the input limit. Check the actual input length. The default context
limit is shorter. [Model card](https://huggingface.co/convaiinnovations/laya-multilingual).

Its authors also report weak zero-shot performance and overconfident scores on
their typed-decisions benchmark. That is a reason to run a bounded pilot, not
evidence about math routing. Use its highest-scoring legal choice. Do not treat
its scores as calibrated probabilities that a Qwen solution will be correct.
A poor result supports a conclusion about this frozen candidate, not all separate
controllers. [Documented limitations](https://huggingface.co/convaiinnovations/laya#honest-limits).

Clef is relevant to Connor's earlier suggestion, but Cloudflare describes
Clef-flash and Clef as using 9B and 27B backbones. They are expensive additions
beside these workers on one 24 GB card. Keep them out of the first local matrix.
[Cloudflare's architecture description](https://blog.cloudflare.com/clef-decision-models/).

Timebox candidate integration before scaling. If Laya cannot expose the required
choice interface or safely consume the context, record that failure. A prompted
small-LLM gateway can exercise the harness as a separately named control. It must
not silently become the claimed System 1 experiment. Fine-tuning the decision
model belongs to a later trained-router condition.

## The gateway contract

```mermaid
flowchart LR
    Q[Question and budget] --> R[Frozen decision model]
    R --> W[Selected Qwen worker generates up to 256 tokens]
    W --> A[Append exact output and charge cost]
    A --> D{Episode finished}
    D -->|No| R
    D -->|Yes| S[Score final response]
```

Use one question and one growing assistant response per episode. The gateway
observes the question and the exact response generated so far. Its other inputs
are current and available workers, generated-token counts, remaining budget and
fixed cost weights. Keep gold answers, correctness, dataset difficulty labels,
question IDs, future outputs, unchosen workers' outputs and eventual response
length outside the router input. IDs remain available to logging and scoring.

The gateway returns one choice: `small`, `medium` or `large`. Selecting the
current worker means continue. A switch changes the next generator, not the text
already generated. For the first run, finish on worker EOS, budget exhaustion or
the shared total output/context limit. An explicit learned STOP action is a later
ablation. A boxed expression alone does not terminate the episode.

Use this fixed decision instruction, with unavailable options removed:

> Choose the worker for the next segment of this math solution. Aim for a correct
> final answer within the remaining weighted output-token budget. Small costs 1
> unit per output token, medium costs 2, and large costs 5. Consider the question
> and the partial solution. Use the least expensive worker you judge sufficient;
> choose a larger worker when the remaining reasoning needs it. Select one of the
> available workers. Do not produce a solution.

Describe the options with their actual model names and costs. Keep the prompt,
option order and model revision fixed for each recorded condition. The instruction
expresses the intended behavior. The pilot measures whether the model follows it.

Proposed starting configuration:

```yaml
worker_models: [Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct]
router_model: convaiinnovations/laya-multilingual
router_device: cpu
router_max_input_tokens: 8192
worker_precision: bf16
worker_temperature: 0
checkpoint_new_tokens: 256
max_generated_tokens_per_episode: 2048
max_worker_context_tokens: 4096
worker_output_cost_weights: [1, 2, 5]
pilot_budget_units_per_question: 2048
later_budget_grid: [1024, 2048, 4096]
subset_seed: 10703
```

The 2,048-token limit is shared across the entire episode, not reset on each
worker call. A generation call receives the minimum of 256 tokens, the remaining
episode allowance, the target worker's context headroom and
`floor(remaining_budget / worker_weight)`. Mask workers unable to generate even
one token. The initial-only condition chooses once and then uses the same caps
without further gateway calls.

If the budget or context permits only a partial chunk, generate that chunk and
terminate, even if a few units remain for a cheaper worker. This avoids an extra
off-schedule routing decision at the end. Use the same chunk continuation path
for fixed workers and initial-only routing. They keep their worker without
calling the gateway. Once its initial choice is made, initial-only routing never
switches through a fallback. Record a worker execution failure and terminate
rather than silently completing that trajectory with another worker.

For gateway inference failures or invalid choices, record the failure. If the
current worker is legal, continue with it. Otherwise, choose the cheapest legal
worker. At the initial decision, choose the cheapest legal worker. If none
is legal, terminate. Report fallback rates. Do not remove failed cases. Do not
silently truncate a router input that exceeds its configured context: record it
and use the same fallback. Preflight must expose such cases before scaling.

Render the target worker's chat prompt followed by the exact assistant prefix,
continuing the same assistant turn. Do not insert a new user turn, paraphrase the
prefix or assume that token IDs or KV caches transfer between models. Preserve
exact generated token IDs for same-worker continuation where supported. Across
workers, preserve the prefix's text and check tokenizer compatibility before
any token-ID reuse.
The repo's existing percentage cuts depend on a completed saved answer. Use
fixed emitted-token checkpoints here.

Score the final concatenated response once with `score_one` in `scripts/score.py`.
That preserves existing treatment of parse failures and capped responses that
already contain an extractable answer. Gold answers enter only after termination.

## Single GPU execution and accounting

The published parameter counts imply approximately 24.5 GB of BF16 weights for
the three workers, before caches and runtime buffers. The first implementation
keeps the small controller on CPU and only one worker on the GPU.
[Qwen model specifications](https://qwenlm.github.io/blog/qwen2.5-llm/).

Evaluate active episodes in rounds. Route each observed prefix, group requests
by the selected worker, load that worker and generate only the next segment.
Then route the resulting nonterminal prefixes in the next round. This follows
the policy's actual choices without generating every possible branch. It also
amortizes loading across requests. Release each worker engine before loading the
next. The existing 0.85 GPU utilization configuration is for a standalone engine.

Do not splice pieces of standalone answers to simulate a mixed-model trajectory.
The next segment must be generated from the actual mixed prefix. Cached output
is reusable only for an identical model revision, input, precision, decoding
configuration and cap. Reused output still incurs its recorded inference cost
in the evaluated policy's accounting.

Record two different resource views:

- **Worker output proxy:** `C_worker = N_small + 2*N_medium + 5*N_large`.
  Count every emitted worker token, including self-router control/delegation
  tokens, discarded text and failed attempts. Remove control markers from the
  scored answer only under the shared continuation contract. Their cost remains.
  This is the hard per-question budget in the first experiment.
- **System measurements:** controller CPU time and wall time, tokenization,
  worker load/unload, input prefill, decoding, queue time, end-to-end time and peak
  memory. A non-generating controller has zero output tokens but nonzero compute.
  Repeated prefix processing must be visible in these measurements.

The proxy is comparable to the repository's earlier token accounting but is not
total system compute or latency. Report accuracy versus this proxy alongside the
measured overhead. A gain on the proxy alone supports only that narrower claim.
Round-based batch execution measures offline throughput. It does not establish
interactive latency or a 20 ms request time.

Use a small batch-size-one timing sample for any latency claim, including model
switching and loading. Keep the current engine resident on a stay and time an
engine replacement only for an actual switch. Report the initial cold start
separately, and exclude cached-output replay from timing samples. If co-resident
quantized workers are explored later, first
measure memory headroom and rerun every matched baseline at that precision.
Do not compare new quantized routes with old BF16 baselines as if precision were
unchanged. The committed AWQ log already records a roughly 139-second 7B load.
weight loading cannot be assumed free.

Keep the main weights at 1/2/5. The protocol's large-worker sensitivity values
3/5/10 can be applied descriptively to recorded token counts. They require fresh
trajectories to claim performance of a policy with those changed budgets and
cost descriptions. Repricing alone does not rerun decisions.

## Data and the minimum run sequence

Follow `prereg/PROTOCOL.md`. The committed new splits contain 2,500 train and
1,500 dev questions per dataset, with 3,473 GSM8K and 4,500 MATH test questions.
Existing Week 1–4 outputs belong to the older reference sets and are background,
not matched controls for new dev runs. Keep the new test sets closed during this
midway work.

| Stage | Fixed scope | Required output |
|---|---|---|
| 0 — integration | 12 train questions per dataset, chosen without outcomes; include long prefixes in the continuation checks | Working decisions, faithful continuations, budget bookkeeping, measured memory and timing. |
| 1 — midway pilot | Same 100 dev questions per dataset for every condition; seed 10703; budget 2,048; checkpoint 256 | Seven primary conditions: three standalone workers, self route 2, matched gateway 2, gateway 3, gateway 3 initial only. Add the unrestricted gateway 2 only if matching Varun requires restrictions. |
| 2 — budget curve | Same pilot IDs at budgets 1,024 and 4,096, if stage 1 runtime permits | Curves under fixed rules; avoid simultaneous changes to prompt and checkpoint size. |
| 3 — expansion | Remaining dev questions under the selected configurations | Better estimates for choosing the final operating points. |
| 4 — final study | Full test splits after configuration freeze | Held-out claims with paired intervals and the protocol's reporting rules. |

Persist exact stage 0 and stage 1 IDs in a manifest before generation. Draw IDs
from the appropriate existing split with a fixed RNG. Record the selection.
If available, use level/subject stratification for the MATH sample. Those labels
are for sampling and analysis only. Do not redraw an inconvenient sample.

The seven-condition stage 1 costs 1,400 question-condition episodes. Blind
mixtures can be computed from the standalone outcomes without additional worker
generation. Register small/large mixture weights at 0, 0.25, 0.5, 0.75 and 1, and
three-worker mixtures on the same 0.25 simplex grid. Include the medium endpoint
when evaluating the blind control. Select any reported mixture operating point
using dev only, freeze its probabilities, and report its realized cost on test.
Do not silently choose a stronger test-specific mixture after seeing outcomes.

For an equal-mean-cost descriptive reference, interpolate the per-question
expected accuracy and cost between predeclared blind policies that bracket the
router's achieved mean cost. Bootstrap the router and reference together. Label
this an analytic reference, not a held-out deployed policy chosen on test. If the
router lies outside the reference cost range, report that an equal-cost comparison
is unavailable. Keep the frozen mixture results alongside this descriptive curve.

Before stage 1, compare forced-stay chunking with uninterrupted greedy generation
for each worker on the same examples and caps. Investigate token or answer drift
beyond repeat-run drift before interpreting routing gains. Exercise all six
directed worker switches and check preserved prefixes, context limits and
budget exhaustion. Compare the controller on short and long states, log its
choice distribution and inspect sensitivity to option ordering on train cases.
Also load each BF16 worker alone at the 4,096-token context limit and establish
that a single sequence fits. Bound concurrent sequences and reduce the generation
microbatch on memory exhaustion, processing multiple microbatches per engine
load. Verify that GPU memory is released before the next engine starts. Stop the
hardware pilot if a single sequence still fails. Change the execution profile
before the matched conditions. These are bounded pilot checks, not a new
benchmark project.

Estimate completion time from stage 0 and the first stage 1 batches, including
engine loads. If the full matrix is too slow, finish the common two-worker
comparison first and report the three-worker extension as pending. If the frozen
controller performs poorly or collapses to one choice, preserve that result.
Stop expansion of that controller. Do not tune on test or present a replacement
router under its name.

## Measures and report layout

For each dataset, condition and budget, report these measures:

- Accuracy with a paired bootstrap 95% interval.
- Mean and p95 worker proxy cost, and emitted tokens by model.
- Completion, truncation and fallback rates, with decision and switch counts.
- Controller p50/p95 time, peak memory and total run duration.

Report per-request latency only
for the separately timed execution mode. Retain all scheduled questions in the
denominator and identify execution failures explicitly.

Use paired bootstrap differences for the predeclared comparisons on the same
questions. Dev intervals are descriptive and do not turn selected configurations
into held-out findings. State whether a cost budget is the per-question cap or
the achieved mean. A fixed test policy that misses an expected mean-cost target
is reported at its actual cost, without retuning.

Produce an accuracy-versus-worker-cost plot with standalone and blind controls.
Add a small cost breakdown table. Add a routing table with the first worker,
switch counts and transitions. Select illustrative trajectories by a fixed rule,
such as the first two IDs in each success/failure category. Include failures.
Do not use examples as evidence of causal improvement.

The midway report must state which controller, checkpoint rule, worker roster,
precision and execution mode were evaluated. It can establish whether this
frozen gateway is promising and what it costs. It cannot establish joint-RL
benefits, general superiority of System 1 models, or deployment latency from
offline batch throughput. Final reporting also retains the protocol's GSM8K
pool check and new-split MATH repeatability requirement.

## Implementation and group handoff

The first implementation is now available in the scripts below and
`scripts/gateway_workers.py`. The README's gateway section contains commands.
Mock GPU validation exercises the scheduler and artifacts, not Laya/Qwen
inference or hardware performance. The current summary tool provides single-run
metrics and post-generation scoring. Paired comparisons, blind controls and plots
in the reporting plan below remain follow-up analysis work.

The implementation keeps the repository's flat scripts layout:

| Change | Responsibility |
|---|---|
| Add an explicit small/medium/large registry and input-file support | Let new runs read the frozen split files without changing old reference outputs. |
| `scripts/gateway.py` | Controller input serialization, action mask and typed-choice adapter; no gold fields. |
| `scripts/run_gateway.py` | Shared episode state, continuation rules, per-episode limits and round-based GPU scheduler. |
| `scripts/gateway_summary.py` | Summarize each run and score real saved outputs. Later: join by question ID, compute matched comparisons and blind controls, write tables and plots. |

Reuse prompt construction and atomic JSONL writing from `common.py`, and scoring
from `score.py`. Reuse bootstrap methodology, but make its input explicit rather
than assuming the old hardcoded two-model files. Record separate raw and scored
outputs under a new experiment directory. Never overwrite the existing results
of record.

Each run needs a configuration manifest. It records the Git commit, exact model
revisions, package versions, precision, device, input IDs and prompt/schema text.
It also records the decoding configuration, seed, budget, checkpoint interval and
worker roster. Each
decision needs its observed prefix, chosen and executed action, fallback reason,
worker token counts, remaining budget and timing. Keep gold and correctness in
scoring records, outside serialized controller requests.

The chat assigns Connor the gateway runs and Varun self-routing. This plan
proposes that Connor also drafts the common experiment contract and that Varun
aligns his control markers and decision opportunities with it. One proposed
assignment for Cady is the standalone 3B run on the shared dev IDs plus report tables.
Another is report drafting while the GPU queue runs. These assignments remain
proposals. One shared GPU means one coordinated queue, not concurrent
worker jobs.

The first handoff to the group must contain the pinned configuration, shared IDs,
exact runnable command and output paths. It must also include expected runtime
from the pilot. The minimum midway deliverable is the matched
two-worker comparison, three standalone endpoints, the three-worker gateway
extension if completed, and an honest overhead breakdown.

## Path to the original RL question

After the frozen comparison, train the gateway on train-only trajectories while
workers remain frozen. Compare that router-only system with independently tuned
workers plus a separately trained router. Finally, compare coordinated router
and worker adapter updates under one system reward. Match training data and
training compute, retain the same inference accounting, and report training cost
separately. Alternating updates can implement coordinated training without
keeping every trainable worker resident at once, but feasibility must be measured.

Those later conditions address Connor's original novelty claim. They must not
delay the first inference-only experiment or be credited to its results.
