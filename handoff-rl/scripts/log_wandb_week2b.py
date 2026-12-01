"""Week 2b: summaries to W&B run "week2b-routers". The grpo-smoke run was logged
live by the trainer; this only adds its summary table."""
import sys
from pathlib import Path

import pandas as pd
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TABLES

NAMES = ["w2b_budget_readout", "w2b_router3_curves", "w2b_router3_operating_points",
         "w2b_agreement_auc", "w2b_agreement_stats", "w2b_grpo_summary",
         "w2b_awq_memory", "w2b_predictions_vs_actual"]


def main():
    run = wandb.init(project="handoff-rl", name="week2b-routers", job_type="eval",
                     settings=wandb.Settings(console="off"))
    tables, summary = {}, {}
    for n in NAMES:
        f = TABLES / f"{n}.csv"
        if not f.exists():
            print(f"skip {n}")
            continue
        df = pd.read_csv(f)
        tables[n] = wandb.Table(dataframe=df)
        print(f"logging {n}: {len(df)} rows")
    run.log(tables)
    for _, r in pd.read_csv(TABLES / "w2b_agreement_auc.csv").iterrows():
        summary[f"auc/{r['dataset']}/{r['score'].replace(' ', '_')}"] = r["auc_greedy_small_is_right"]
    g = pd.read_csv(TABLES / "w2b_grpo_summary.csv").iloc[0]
    for k in ("seconds_per_step_hf", "seconds_per_step_vllm_colocate",
              "peak_reserved_gib", "eval_before_pct", "eval_after_pct",
              "est_500_steps_hours_hf", "est_500_steps_hours_vllm"):
        summary[f"grpo/{k}"] = g[k]
    a = pd.read_csv(TABLES / "w2b_awq_memory.csv").iloc[0]
    for k in ("bf16_7b_accuracy_pct", "awq_4bit_7b_accuracy_pct", "awq_peak_gib"):
        summary[f"awq/{k}"] = a[k]
    run.summary.update(summary)
    print(f"logged {len(summary)} scalars; run url: {run.url}")
    run.finish()


if __name__ == "__main__":
    main()
