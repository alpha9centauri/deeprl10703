"""Score E1 against its preregistration and draw its figures.

    .venv/bin/python e1/report.py --tag full

Reads results/<tag>/ from run.py and prereg/e1_predictions.json, which was committed
before any E1 data existed. Writes e1_predictions_vs_actual.csv and two figures.

Colours are slots 1-3 of the data-viz reference palette that the repository's own
figures validated (scripts/plots.py), copied so this folder stays self-contained.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import HERE as ROOT, RESULTS

SURFACE, INK, INK2, GRID, REF = "#fcfcfb", "#0b0b0b", "#52514e", "#dedcd6", "#8a887f"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
PRIMARY = 0.3


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)


def predictions_vs_actual(out):
    pred = json.loads((ROOT / "prereg" / "e1_predictions.json").read_text())
    act = json.loads((out / "e1_actuals.json").read_text())
    rows = []
    for key, want in pred.items():
        got = act.get(key)
        if isinstance(want, bool):
            verdict = "hit" if bool(got) == want else "MISS"
            diff = ""
        else:
            diff = round(float(got) - float(want), 3)
            verdict = ""
        rows.append({"quantity": key, "predicted": want, "actual": got,
                     "difference": diff, "verdict": verdict})
    table = pd.DataFrame(rows)
    table.to_csv(out / "e1_predictions_vs_actual.csv", index=False)
    return table


def frontier(out):
    summ = pd.read_csv(out / "e1_summary.csv")
    seeds = pd.read_csv(out / "e1_seeds.csv")
    rl = (seeds[seeds.policy.isin(["A2", "S4"])]
          .groupby(["policy", "split", "lambda"], as_index=False).mean(numeric_only=True))
    both = pd.concat([summ, rl])
    test = both[both.split == "test"]

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    small = test[test.policy == "1.5B alone"].iloc[0]
    large = test[test.policy == "7B alone"].iloc[0]
    ax.plot([small.mean_cost, large.mean_cost], [small.accuracy, large.accuracy],
            color=REF, linewidth=1.4, linestyle="--", zorder=2)
    for row, label in ((small, "1.5B alone"), (large, "7B alone")):
        ax.scatter(row.mean_cost, row.accuracy, s=50, color=INK2, zorder=4)
        ax.annotate(label, (row.mean_cost, row.accuracy), textcoords="offset points",
                    xytext=(6, -12), fontsize=8, color=INK2)
    series = [("A1", "A1 supervised, at start", S1, "-", "o"),
              ("A2", "A2 REINFORCE, at start", S1, ":", "o"),
              ("S3", "S3 optimal stopping", S2, "-", "s"),
              ("S4", "S4 REINFORCE stopping", S2, ":", "s"),
              ("S1", "S1 threshold rule", S3, "-", "^")]
    for name, label, color, dash, marker in series:
        g = test[test.policy == name].sort_values("mean_cost")
        ax.plot(g.mean_cost, g.accuracy, color=color, linestyle=dash, linewidth=1.8,
                marker=marker, markersize=4.5, markeredgecolor=SURFACE, zorder=3, label=label)
    ax.set_xlabel("mean weighted cost per question (1.5B tokens x 1 + 7B tokens x 5)",
                  fontsize=8.5, color=INK2)
    ax.set_ylabel("accuracy (%)", fontsize=8.5, color=INK2)
    ax.set_title("MATH test, 4,500 questions: one point per cost weight", fontsize=10,
                 color=INK, loc="left")
    leg = ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    fig.savefig(out / "e1_frontier.png", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    out = RESULTS / args.tag
    print(predictions_vs_actual(out).to_string(index=False))
    frontier(out)
    print(f"\nwrote {out / 'e1_predictions_vs_actual.csv'} and {out / 'e1_frontier.png'}")


if __name__ == "__main__":
    main()
