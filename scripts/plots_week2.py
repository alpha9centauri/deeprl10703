"""Week 2 step 7 plots: Week 1 points and ceiling, plus the three router curves.

New files; the Week 1 plots are not overwritten.

Colour: the three router curves take slots 1-3 of the data-viz reference
categorical palette, validated with that skill's validator at --pairs all --mode
light (all checks pass; contrast WARN on aqua at 2.74:1, relieved by the legend,
the direct label on every operating point, and the CSV table view). The Week 1
points and the ceiling are drawn in neutral ink rather than a categorical hue:
they are reference marks identified by their own labels, not series.

Only the boxed-log-prob version of Router 1 is plotted, that being the main score;
the mean-log-prob version is in tables/w2_operating_points.csv.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, TABLES
from plots import INK, INK2, GRID, SURFACE, S1, S2, S3, separate, style

NICE = {"gsm8k": "GSM8K (1319 questions)", "math500": "MATH-500 (500 questions)"}
REF_INK = "#8a887f"
CURVES = [("Router 1a (boxed logprob -> big)", "Router 1a -> big alone", S1),
          ("Router 1b (boxed logprob -> h25)", "Router 1b -> handoff 25%", S2),
          ("Router 2 (supervised)", "Router 2 (supervised)", S3)]
W1_ORDER = ["small alone", "handoff 25%", "handoff 50%", "handoff 75%", "big alone"]


def main():
    pts = pd.read_csv(TABLES / "strategy_points.csv")
    cur = pd.read_csv(TABLES / "w2_router_curves.csv")
    ops = pd.read_csv(TABLES / "w2_operating_points.csv")
    PLOTS.mkdir(parents=True, exist_ok=True)

    for ds in ("gsm8k", "math500"):
        fig, ax = plt.subplots(figsize=(8.6, 6.6), dpi=200)
        fig.patch.set_facecolor(SURFACE)
        style(ax)

        g = pts[pts.dataset == ds]
        w1 = g[g.strategy.isin(W1_ORDER)].set_index("strategy").loc[W1_ORDER].reset_index()
        ceil = g[g.strategy == "best-case ceiling"]
        ax.scatter(w1.mean_cost, w1.accuracy, s=80, color=REF_INK, edgecolor=SURFACE,
                   linewidths=1.4, zorder=3, label="Week 1 strategy")
        ax.scatter(ceil.mean_cost, ceil.accuracy, s=260, marker="*", color=REF_INK,
                   edgecolor=SURFACE, linewidths=1.0, zorder=4, label="Week 1 ceiling")

        anns, xy, curve_xy = [], [], []
        for _, r in pd.concat([w1, ceil]).iterrows():
            anns.append(ax.annotate(f"{r.strategy}\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
                                    (r.mean_cost, r.accuracy), textcoords="offset points",
                                    xytext=(13, 8), fontsize=7.5, color=INK2, linespacing=1.3))
            xy.append((r.mean_cost, r.accuracy))

        for name, nice, colour in CURVES:
            c = cur[(cur.dataset == ds) & (cur.c_b == 5.0) & (cur.router == name)]
            c = c.sort_values("mean_cost")
            ax.plot(c.mean_cost, c.accuracy, color=colour, linewidth=2.0, zorder=5,
                    label=nice, solid_capstyle="round")
            curve_xy.extend(zip(c.mean_cost, c.accuracy))
            ax.scatter(c.mean_cost, c.accuracy, s=14, color=colour, zorder=5,
                       edgecolor=SURFACE, linewidths=0.8)
            o = ops[(ops.dataset == ds) & (ops.c_b == 5.0) & (ops.router == name)].iloc[0]
            ax.scatter([o.mean_cost], [o.accuracy], s=150, marker="D", color=colour,
                       edgecolor=SURFACE, linewidths=1.6, zorder=6)
            anns.append(ax.annotate(f"{nice}\noperating point {o.accuracy:.1f}%  ·  "
                                    f"{o.mean_cost:.0f}",
                                    (o.mean_cost, o.accuracy), textcoords="offset points",
                                    xytext=(9, -22), fontsize=7.5, color=INK2,
                                    linespacing=1.3))
            xy.append((o.mean_cost, o.accuracy))

        ax.set_xlabel("mean cost per question   (small tokens x 1  +  big tokens x 5)",
                      fontsize=9.5, color=INK2)
        ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
        ax.set_title(f"Routers vs Week 1 - {NICE[ds]}", fontsize=12, color=INK,
                     pad=12, loc="left")
        lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi - lo) * 0.14, hi + (hi - lo) * 0.26)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi - lo) * 0.12, hi + (hi - lo) * 0.10)
        # legend below the plot: above it, two rows of entries sat on the title
        leg = ax.legend(frameon=False, fontsize=8.5, ncol=3,
                        bbox_to_anchor=(0.0, -0.22, 1.0, 0.10), loc="upper left",
                        borderaxespad=0.0)
        for t in leg.get_texts():
            t.set_color(INK2)
        fig.tight_layout(rect=(0, 0.17, 1, 1))
        fig.text(0.012, 0.015,
                 "Week 1 handoff points are charged only the prefix. Router curves are "
                 "charged the full small answer,\nwhich is already spent by the time "
                 "they decide, so the two are not directly comparable on cost.",
                 fontsize=7.5, color=REF_INK, va="bottom", linespacing=1.4)
        separate(fig, ax, anns, xy + curve_xy)
        out = PLOTS / f"w2_cost_accuracy_{ds}.png"
        fig.savefig(out, facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
