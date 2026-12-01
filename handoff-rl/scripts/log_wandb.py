"""Step 10: log the summary numbers to W&B project "handoff-rl". Summaries only.

Raw and scored generations are never uploaded. The credential is read by wandb
itself from ~/.netrc; it is never read, printed or copied by this script.
"""
import sys
from pathlib import Path

import pandas as pd
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TABLES


def main():
    run = wandb.init(project="handoff-rl", name="week1-summary", job_type="eval",
                     settings=wandb.Settings(console="off"))
    tables = {}
    for name in ("baselines", "handoff", "ceiling", "strategy_points",
                 "math500_by_level", "predictions_vs_actual"):
        f = TABLES / f"{name}.csv"
        if not f.exists():
            print(f"skip {name}: {f} missing")
            continue
        df = pd.read_csv(f)
        tables[name] = wandb.Table(dataframe=df)
        print(f"logging {name}: {len(df)} rows")
    run.log(tables)

    # a few scalars so the runs page is readable without opening the tables
    base = pd.read_csv(TABLES / "baselines.csv")
    summary = {}
    for _, r in base.iterrows():
        tag = "small" if "1.5B" in r["model"] else "big"
        summary[f"acc/{tag}/{r['dataset']}"] = r["accuracy"]
        summary[f"tokens/{tag}/{r['dataset']}"] = r["mean_gen_tokens"]
    hand = pd.read_csv(TABLES / "handoff.csv")
    for _, r in hand.iterrows():
        summary[f"acc/handoff{r['cut_pct']}/{r['dataset']}"] = r["accuracy"]
        summary[f"cost/handoff{r['cut_pct']}/{r['dataset']}"] = r["mean_total_cost_cb5"]
    ceil = pd.read_csv(TABLES / "ceiling.csv")
    for _, r in ceil.iterrows():
        summary[f"ceiling/acc/cb{r['c_b']:g}/{r['dataset']}"] = r["ceiling_accuracy"]
        summary[f"ceiling/cost/cb{r['c_b']:g}/{r['dataset']}"] = r["ceiling_mean_cost"]
    run.summary.update(summary)
    print(f"logged {len(summary)} summary scalars to project handoff-rl")
    print(f"run url: {run.url}")
    run.finish()


if __name__ == "__main__":
    main()
