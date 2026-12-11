# Archive — the raw data, kept because the working box was wiped

The handoff-rl working tree on gpu5 (`/data_new/vchandr2/handoff-rl`, 187 GB) was
deleted on **2026-12-11** once the project finished. Everything that could not be
regenerated was moved here first. The LoRA adapters and the merged full-weight
checkpoints were **not** kept: they are 164 GB, and nothing in the report depends
on being able to load them again.

| archive | contents | why it is here |
|---|---|---|
| `results_raw.tar.gz` | `results/raw/` — 291 MB of generations | the only record of what the models actually wrote; the scored files keep correctness but drop the text |
| `results_scored.tar.gz` | `results/scored/` and `results/features/` | per-question correctness and cost behind the week-1/2/3/5 tables, plus the Router 2 features |
| `audit_runlogs.tar.gz` | every `audit/*.runlog` and chain/watch log | the provenance behind `tables/gpu_hours.csv` and `report/2026-12-07_report-figs2/is_ratio.png`; TRL's per-step importance-sampling ratios are only in here |

Unpack with `tar -xzf <file>` from `handoff-rl/`.

Everything else was committed in browsable form: the per-run `rollout_stats.json`
and `train_summary.json` for all 20 runs, every verdict / selection / primary
JSON, the 1,000-question final2 pool, the group-mix diagnostic, the warm-up gate
files, and all 19 per-question held-out TEST outputs under `runs/main1/`.

| `runs_dev_eval.tar.gz` | `runs/main1/eval_*.jsonl`, `devref_*.jsonl` | per-question DEV outputs for all 102 evaluated checkpoints, behind every DEV table; unpack into `runs/main1/` |
