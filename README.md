# deeprl10703 — Qwen2.5 maths baselines

Measures how well two instruction-tuned Qwen2.5 models solve grade-school and
competition maths problems on their own, under one fixed set of generation
settings. Everything here is measurement: no training, no fine-tuning.

The point of the repo is that the four numbers below are reproducible from the
code and the saved outputs, and that they line up with the figures Qwen published
for the same models, which is what tells us the prompt, the chat template and the
scoring are set up correctly.

## Models and datasets

| | |
|---|---|
| Small model | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| Big model | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| GSM8K | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k), config `main`, split `test` — 1319 questions |
| MATH-500 | [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), split `test` — 500 questions |

Each model is run alone on each dataset, so there are four runs:
`small-gsm8k`, `small-math500`, `big-gsm8k`, `big-math500`.

## Results

| Model | Dataset | Accuracy (%) | Mean generated tokens | n |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | GSM8K | 74.91 | 311.4 | 1319 |
| Qwen2.5-7B-Instruct | GSM8K | 91.74 | 292.2 | 1319 |
| Qwen2.5-1.5B-Instruct | MATH-500 | 54.80 | 610.8 | 500 |
| Qwen2.5-7B-Instruct | MATH-500 | 76.40 | 623.9 | 500 |

Also in [`tables/baselines.csv`](tables/baselines.csv).

## Reference check against Qwen's published numbers

| Model | Dataset | Ours (%) | Published (%) | Published benchmark | Difference |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | GSM8K | 74.91 | 73.2 | GSM8K | +1.71 |
| Qwen2.5-7B-Instruct | GSM8K | 91.74 | 91.6 | GSM8K | +0.14 |
| Qwen2.5-1.5B-Instruct | MATH-500 | 54.80 | 55.2 | MATH | −0.40 |
| Qwen2.5-7B-Instruct | MATH-500 | 76.40 | 75.5 | MATH | +0.90 |

Source for the published figures: the official Qwen2.5-LLM blog post,
<https://qwenlm.github.io/blog/qwen2.5-llm/> (the same tables appear in the
Qwen2.5 Technical Report, [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)).

Worst difference is 1.71 points. Two caveats on reading this table:

- Qwen's MATH column is the **full MATH** benchmark. MATH-500 is a 500-problem
  subset of it, so the two are close but not the same measurement, and a small
  difference is expected rather than a problem.
- Qwen evaluated with their own harness and prompt. This repo uses one fixed
  prompt and a 2048-token cap, so small differences in either direction are
  normal.

Also in [`tables/reference_check.csv`](tables/reference_check.csv).

## Generation settings

Identical for every run:

| Setting | Value |
|---|---|
| Engine | vLLM |
| Decoding | greedy (`temperature=0`) |
| `max_tokens` | 2048 |
| `max_model_len` | 4096 |
| `gpu_memory_utilization` | 0.85 |
| Chat template | each model's own, via `tokenizer.apply_chat_template(..., add_generation_prompt=True)` |

The user message is the question, then a newline, then exactly this line:

```
Please reason step by step, and put your final answer within \boxed{}.
```

So the full prompt the small model sees for a GSM8K question is:

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
<QUESTION>
Please reason step by step, and put your final answer within \boxed{}.<|im_end|>
<|im_start|>assistant
```

### Scoring

Answers are scored with [`math-verify`](https://pypi.org/project/math-verify/),
which compares the final `\boxed{...}` answer against the gold answer and accepts
mathematically equivalent forms (so `\frac{1}{2}` and `0.5` both count). An output
with no parseable answer counts as wrong.

The gold answer is the number after `####` for GSM8K, and the `answer` field for
MATH-500.

## Setup

```bash
conda create -y -n deeprl10703 python=3.10
conda activate deeprl10703
pip install -r requirements.txt
```

`requirements.txt` explains why vLLM is pinned to 0.19.1 — it is a CUDA 12 vs
CUDA 13 driver constraint, and worth reading before you change it.

Model weights are not in this repo. They are downloaded from Hugging Face on the
first run (about 3 GB for the 1.5B, about 15 GB for the 7B). To keep them out of
your home directory, set a cache location first:

```bash
export HF_HOME=/path/with/space/hf_cache
```

## Reproducing the runs

The question sets are committed in `data/`, so step 0 is only needed if you want
to rebuild them from the source datasets:

```bash
python scripts/prepare_data.py          # writes data/gsm8k_test.jsonl and data/math500_test.jsonl
```

Each run generates first and scores second, so scoring can be redone without
touching the GPU. `run_gen.py` refuses to start unless exactly one GPU is visible
and `CUDA_VISIBLE_DEVICES` is `1`; change that guard if your machine differs.

```bash
# the four runs, one at a time (each loads a model, so do not run them in parallel)
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset gsm8k   --model small --run-name small-gsm8k
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset math500 --model small --run-name small-math500
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset gsm8k   --model big   --run-name big-gsm8k
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset math500 --model big   --run-name big-math500

# score each run
python scripts/score.py --run small-gsm8k
python scripts/score.py --run small-math500
python scripts/score.py --run big-gsm8k
python scripts/score.py --run big-math500

# rebuild both tables
python scripts/summarize_baselines.py
```

A quick end-to-end check on 8 questions, which takes about two minutes:

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/run_gen.py --dataset gsm8k --model small \
    --run-name smoke-small-gsm8k --max-questions 8
python scripts/score.py --run smoke-small-gsm8k
```

Smoke outputs are gitignored.

### Rough runtimes

On one RTX A5000 (24 GB): the 1.5B takes about 2 minutes on GSM8K and about 1.5
minutes on MATH-500; the 7B takes about 6 minutes and 4 minutes. The 7B run
includes a one-off ~15 GB weight download the first time.

## What is in the repo

```
scripts/prepare_data.py          build data/*.jsonl from the source datasets
scripts/common.py                paths, model ids, generation settings, prompt construction
scripts/run_gen.py               run one model over one dataset, save raw generations
scripts/score.py                 score a saved raw run with math-verify
scripts/summarize_baselines.py   build tables/baselines.csv and tables/reference_check.csv

data/                            the two question sets, with stable ids
results/baselines/raw/           raw generations, saved before any scoring
results/baselines/scored/        the same rows plus a correct/incorrect verdict
tables/                          the two tables above
```

`results/baselines/raw/*.jsonl` has one JSON object per question: the id, the
gold answer, the exact prompt sent, the model's output text, the generated token
count and ids, and vLLM's finish reason. The scored files add `correct` and
`score_note`, and drop the token ids to stay small.

Raw generations are written before anything is scored, and rewritten after every
chunk of 256 questions, so an interrupted run keeps the work it had already done.

## A note on exact reproducibility

Re-running the generation will reproduce these accuracies to within a few tenths
of a point, but not the output text word for word. vLLM's batched greedy decoding
is not bit-for-bit deterministic: which questions share a batch affects
floating-point reduction order, which occasionally flips a near-tied token and
sends the rest of that answer down a different path. The saved outputs in
`results/` are the exact ones behind the numbers above.
