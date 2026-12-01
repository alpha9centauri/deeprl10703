"""Week 2 step 8: summary numbers to W&B project "handoff-rl", run "week2-routers".

Summaries only; raw generations, log-probs and features are never uploaded. The
credential is read by wandb from ~/.netrc and is never read or printed here.
"""
import sys
from pathlib import Path

import pandas as pd
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TABLES

NAMES = ["w2_ceiling_choice_counts", "w2_small_wrong_rescue", "w2_logprob_alignment",
         "w2_run_noise", "w2_operating_points", "w2_router_curves", "w2_router2_auc",
         "w2_success", "w2_predictions_vs_actual"]


def main():
    run = wandb.init(project="handoff-rl", name="week2-routers", job_type="eval",
                     settings=wandb.Settings(console="off"))
    tables = {}
    for n in NAMES:
        f = TABLES / f"{n}.csv"
        if not f.exists():
            print(f"skip {n}: missing")
            continue
        df = pd.read_csv(f)
        tables[n] = wandb.Table(dataframe=df)
        print(f"logging {n}: {len(df)} rows")
    run.log(tables)

    summary = {}
    ops = pd.read_csv(TABLES / "w2_operating_points.csv")
    for _, r in ops[ops.c_b == 5.0].iterrows():
        key = r["router"].replace(" ", "_").replace("(", "").replace(")", "").replace("->", "to")
        summary[f"op/acc/{r['dataset']}/{key}"] = r["accuracy"]
        summary[f"op/cost/{r['dataset']}/{key}"] = r["mean_cost"]
        summary[f"op/pct_big/{r['dataset']}/{key}"] = r["pct_of_big_alone"]
    for _, r in pd.read_csv(TABLES / "w2_router2_auc.csv").iterrows():
        summary[f"auc/{r['dataset']}"] = r["auc_small_alone_is_right"]
    for _, r in pd.read_csv(TABLES / "w2_success.csv").iterrows():
        summary[f"success/{r['dataset']}"] = r["result"]
    for _, r in pd.read_csv(TABLES / "w2_run_noise.csv").iterrows():
        summary[f"noise/acc_diff/{r['dataset']}"] = r["difference"]
        summary[f"noise/agreement/{r['dataset']}"] = r["per_question_correctness_agreement_pct"]
    run.summary.update(summary)
    print(f"logged {len(summary)} summary scalars")
    print(f"run url: {run.url}")
    run.finish()


if __name__ == "__main__":
    main()
