"""Week 2: predictions vs actual, and the pass/fail table for the success criterion."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PREREG, TABLES

ACC_BAND, COST_FRAC = 1.0, 0.60
# the boxed-log-prob version is the pre-registered main score for Router 1
MAIN = {"1a": "Router 1a (boxed logprob -> big)",
        "1b": "Router 1b (boxed logprob -> h25)",
        "2": "Router 2 (supervised)"}


def main():
    ops = pd.read_csv(TABLES / "w2_operating_points.csv")
    auc = pd.read_csv(TABLES / "w2_router2_auc.csv").set_index("dataset")
    noise = pd.read_csv(TABLES / "w2_run_noise.csv").set_index("dataset")
    preds = json.loads((PREREG / "prereg_week2_predictions.json").read_text())

    # predictions vs actual
    rows = []
    for ds in ("gsm8k", "math500"):
        g = ops[(ops.dataset == ds) & (ops.c_b == 5.0)].set_index("router")
        for tag, name in MAIN.items():
            r = g.loc[name]
            for kind, col in (("acc", "accuracy"), ("cost", "mean_cost")):
                k = f"router_{kind}:{tag}:{ds}"
                rows.append({"quantity": k, "predicted": preds[k],
                             "actual": round(float(r[col]), 2),
                             "difference": round(float(r[col]) - preds[k], 2)})
        k = f"auc:{ds}"
        rows.append({"quantity": k, "predicted": preds[k],
                     "actual": float(auc.loc[ds, "auc_small_alone_is_right"]),
                     "difference": round(float(auc.loc[ds, "auc_small_alone_is_right"])
                                         - preds[k], 4)})
    pd.DataFrame(rows).to_csv(TABLES / "w2_predictions_vs_actual.csv", index=False)

    # success criterion
    out = []
    for ds in ("gsm8k", "math500"):
        g = ops[(ops.dataset == ds) & (ops.c_b == 5.0)]
        big = g[g.router == "big alone (reference)"].iloc[0]
        acc_bar = float(big.accuracy) - ACC_BAND
        cost_bar = float(big.mean_cost) * COST_FRAC
        cand = g[~g.router.str.contains("reference")]
        passing = cand[(cand.accuracy >= acc_bar) & (cand.mean_cost <= cost_bar)]
        best = cand.loc[cand.accuracy.idxmax()]
        nz = float(abs(noise.loc[ds, "difference"]))
        out.append({
            "dataset": ds,
            "big_alone_accuracy": float(big.accuracy),
            "accuracy_bar": round(acc_bar, 2),
            "big_alone_mean_cost": float(big.mean_cost),
            "cost_bar_60pct": round(cost_bar, 1),
            "n_routers_meeting_both": len(passing),
            "result": "PASS" if len(passing) else "FAIL",
            "best_accuracy_router": best.router,
            "best_accuracy": float(best.accuracy),
            "best_router_cost": float(best.mean_cost),
            "best_router_pct_of_big": float(best.pct_of_big_alone),
            "best_router_acc_minus_big": float(best.acc_minus_big_alone),
            "run_to_run_noise_points": nz,
            "margin_larger_than_noise": bool(abs(float(best.acc_minus_big_alone)) > nz),
        })
    pd.DataFrame(out).to_csv(TABLES / "w2_success.csv", index=False)
    for f in ("w2_predictions_vs_actual", "w2_success"):
        print(f"wrote {TABLES/f}.csv")
    print()
    print(pd.DataFrame(out)[["dataset", "accuracy_bar", "cost_bar_60pct", "result",
                             "best_accuracy_router", "best_accuracy",
                             "best_router_pct_of_big", "best_router_acc_minus_big",
                             "run_to_run_noise_points",
                             "margin_larger_than_noise"]].to_string(index=False))
    print()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
