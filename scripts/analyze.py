"""Steps 8 and the report tables. CPU only, no GPU, reads results/scored/ only.

Writes tables/baselines.csv, tables/handoff.csv, tables/ceiling.csv,
tables/strategy_points.csv (what the plots use) and tables/predictions_vs_actual.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    C_BIG_DEFAULT,
    C_BIG_SWEEP,
    C_SMALL,
    CUTS,
    DATASETS,
    PREREG,
    SCORED,
    TABLES,
    read_jsonl,
)


def load(run):
    return {r["id"]: r for r in read_jsonl(SCORED / f"{run}.jsonl")}


def per_dataset(ds):
    """Join every strategy for one dataset on question id."""
    small = load(f"small-{ds}")
    big = load(f"big-{ds}")
    hand = {c: load(f"handoff{c}-{ds}") for c in CUTS}
    ids = sorted(small)
    rows = []
    for qid in ids:
        s, b = small[qid], big[qid]
        rec = {
            "id": qid,
            "dataset": ds,
            "level": s.get("level"),
            "small_correct": s["correct"],
            "small_tokens": s["gen_tokens"],
            "big_correct": b["correct"],
            "big_tokens": b["gen_tokens"],
        }
        for c in CUTS:
            h = hand[c][qid]
            rec[f"h{c}_correct"] = h["correct"]
            rec[f"h{c}_small_tokens"] = h["small_tokens_before_cut"]
            rec[f"h{c}_big_tokens"] = h["big_tokens"]
            rec[f"h{c}_cut_rule"] = h["cut_rule"]
        rows.append(rec)
    return pd.DataFrame(rows)


def costs(df, c_b):
    """Cost of each option, per question."""
    out = pd.DataFrame(index=df.index)
    out["small"] = df["small_tokens"] * C_SMALL
    out["big"] = df["big_tokens"] * c_b
    for c in CUTS:
        out[f"h{c}"] = df[f"h{c}_small_tokens"] * C_SMALL + df[f"h{c}_big_tokens"] * c_b
    return out


def correctness(df):
    out = pd.DataFrame(index=df.index)
    out["small"] = df["small_correct"]
    out["big"] = df["big_correct"]
    for c in CUTS:
        out[f"h{c}"] = df[f"h{c}_correct"]
    return out


OPTIONS = ["small"] + [f"h{c}" for c in CUTS] + ["big"]


def ceiling(df, c_b):
    """Cheapest correct option per question; wrong questions charged big-alone cost."""
    cost, ok = costs(df, c_b), correctness(df)
    chosen_cost, chosen, n_right = [], [], 0
    for i in df.index:
        cands = [(cost.at[i, o], o) for o in OPTIONS if ok.at[i, o]]
        if cands:
            c, o = min(cands, key=lambda t: t[0])
            n_right += 1
        else:
            c, o = cost.at[i, "big"], "none_correct"
        chosen_cost.append(c)
        chosen.append(o)
    return {
        "accuracy": 100.0 * n_right / len(df),
        "mean_cost": float(sum(chosen_cost) / len(df)),
        "chosen": pd.Series(chosen, index=df.index),
    }


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    joined = {ds: per_dataset(ds) for ds in DATASETS}
    for ds, df in joined.items():
        df.to_csv(TABLES / f"joined_{ds}.csv", index=False)

    # (a) baselines
    base = []
    for ds, df in joined.items():
        for tag, model in (("small", "Qwen2.5-1.5B-Instruct"), ("big", "Qwen2.5-7B-Instruct")):
            base.append(
                {
                    "model": model,
                    "dataset": ds,
                    "accuracy": round(100.0 * df[f"{tag}_correct"].mean(), 2),
                    "mean_gen_tokens": round(df[f"{tag}_tokens"].mean(), 1),
                    "n": len(df),
                }
            )
    pd.DataFrame(base).to_csv(TABLES / "baselines.csv", index=False)

    # (b) handoff
    hrows = []
    for ds, df in joined.items():
        for c in CUTS:
            cost = df[f"h{c}_small_tokens"] * C_SMALL + df[f"h{c}_big_tokens"] * C_BIG_DEFAULT
            sr, sw = df[df["small_correct"]], df[~df["small_correct"]]
            hrows.append(
                {
                    "dataset": ds,
                    "cut_pct": c,
                    "accuracy": round(100.0 * df[f"h{c}_correct"].mean(), 2),
                    "mean_small_tokens": round(df[f"h{c}_small_tokens"].mean(), 1),
                    "mean_big_tokens": round(df[f"h{c}_big_tokens"].mean(), 1),
                    "mean_total_cost_cb5": round(cost.mean(), 1),
                    "acc_when_small_full_right": round(100.0 * sr[f"h{c}_correct"].mean(), 2)
                    if len(sr)
                    else float("nan"),
                    "n_small_full_right": len(sr),
                    "acc_when_small_full_wrong": round(100.0 * sw[f"h{c}_correct"].mean(), 2)
                    if len(sw)
                    else float("nan"),
                    "n_small_full_wrong": len(sw),
                    "cut_rule_counts": json.dumps(
                        df[f"h{c}_cut_rule"].value_counts().to_dict()
                    ),
                }
            )
    pd.DataFrame(hrows).to_csv(TABLES / "handoff.csv", index=False)

    # (c) ceiling
    crows = []
    for ds, df in joined.items():
        for c_b in C_BIG_SWEEP:
            res = ceiling(df, c_b)
            bigcost = (df["big_tokens"] * c_b).mean()
            crows.append(
                {
                    "dataset": ds,
                    "c_b": c_b,
                    "ceiling_accuracy": round(res["accuracy"], 2),
                    "ceiling_mean_cost": round(res["mean_cost"], 1),
                    "big_alone_accuracy": round(100.0 * df["big_correct"].mean(), 2),
                    "big_alone_mean_cost": round(bigcost, 1),
                    "chosen_counts": json.dumps(res["chosen"].value_counts().to_dict()),
                }
            )
    pd.DataFrame(crows).to_csv(TABLES / "ceiling.csv", index=False)

    # points for the plots, at c_b = 5
    prows = []
    for ds, df in joined.items():
        cost, ok = costs(df, C_BIG_DEFAULT), correctness(df)
        for o in OPTIONS:
            prows.append(
                {
                    "dataset": ds,
                    "strategy": {"small": "small alone", "big": "big alone"}.get(
                        o, f"handoff {o[1:]}%"
                    ),
                    "accuracy": round(100.0 * ok[o].mean(), 2),
                    "mean_cost": round(cost[o].mean(), 1),
                }
            )
        res = ceiling(df, C_BIG_DEFAULT)
        prows.append(
            {
                "dataset": ds,
                "strategy": "best-case ceiling",
                "accuracy": round(res["accuracy"], 2),
                "mean_cost": round(res["mean_cost"], 1),
            }
        )
    pd.DataFrame(prows).to_csv(TABLES / "strategy_points.csv", index=False)

    # accuracy by MATH-500 level
    m = joined["math500"]
    lrows = []
    for lvl, g in m.groupby("level"):
        lrows.append(
            {
                "level": lvl,
                "n": len(g),
                "small_alone": round(100.0 * g["small_correct"].mean(), 2),
                "big_alone": round(100.0 * g["big_correct"].mean(), 2),
                "handoff_50": round(100.0 * g["h50_correct"].mean(), 2),
            }
        )
    pd.DataFrame(lrows).sort_values("level").to_csv(TABLES / "math500_by_level.csv", index=False)

    # (d) predictions vs actual
    pred_file = PREREG / "prereg_predictions.json"
    if pred_file.exists():
        preds = json.loads(pred_file.read_text())
        act = {}
        for r in base:
            tag = "small" if "1.5B" in r["model"] else "big"
            act[f"acc:{tag}:{r['dataset']}"] = r["accuracy"]
            act[f"tok:{tag}:{r['dataset']}"] = r["mean_gen_tokens"]
        for r in hrows:
            act[f"acc:h{r['cut_pct']}:{r['dataset']}"] = r["accuracy"]
        for r in crows:
            act[f"ceil_acc:{r['c_b']}:{r['dataset']}"] = r["ceiling_accuracy"]
        rows = []
        for k, v in preds.items():
            a = act.get(k)
            rows.append(
                {
                    "quantity": k,
                    "predicted": v,
                    "actual": a,
                    "difference": None if a is None else round(a - v, 2),
                }
            )
        pd.DataFrame(rows).to_csv(TABLES / "predictions_vs_actual.csv", index=False)

    for f in sorted(TABLES.glob("*.csv")):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
