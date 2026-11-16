"""Week 2b B6 plots: small alone, big alone, ceiling, Router 2, Router 2+,
Router 3a at k = 2 and k = 4. New files; nothing earlier is overwritten.

Four curve series would exceed the three-slot all-pairs cap of the reference
categorical palette, so Router 3a k=2 and k=4 share one hue and are separated by
line style plus their own direct labels - identity never rests on colour alone.
Palette validated at --pairs all --mode light (slots 1-3: all checks pass, contrast
WARN on aqua relieved by direct labels and the CSV table view).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, TABLES
from plots import INK, INK2, SURFACE, S1, S2, S3, separate, style

NICE = {"gsm8k": "GSM8K (1319 questions)", "math500": "MATH-500 (500 questions)"}
REF_INK = "#8a887f"
CURVES = [("Router 2 (supervised)", "Router 2", S1, "-"),
          ("Router 2+ (agreement k=2)", "Router 2+ (agreement k=2)", S2, "-"),
          ("Router 3a (agreement k=2)", "Router 3a k=2", S3, "-"),
          ("Router 3a (agreement k=4)", "Router 3a k=4", S3, "--")]
FIXED = ["small alone", "big alone", "best-case ceiling"]


def main():
    pts = pd.read_csv(TABLES / "strategy_points.csv")
    cur = pd.concat([pd.read_csv(TABLES / "w2_router_curves.csv"),
                     pd.read_csv(TABLES / "w2b_router3_curves.csv")], ignore_index=True)
    ops = pd.concat([pd.read_csv(TABLES / "w2_operating_points.csv"),
                     pd.read_csv(TABLES / "w2b_router3_operating_points.csv")],
                    ignore_index=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    for ds in ("gsm8k", "math500"):
        fig, ax = plt.subplots(figsize=(8.6, 6.6), dpi=200)
        fig.patch.set_facecolor(SURFACE)
        style(ax)
        anns, xy, obstacles = [], [], []

        g = pts[(pts.dataset == ds) & (pts.strategy.isin(FIXED))]
        for _, r in g.iterrows():
            mk = "*" if r.strategy == "best-case ceiling" else "o"
            ax.scatter([r.mean_cost], [r.accuracy], s=260 if mk == "*" else 80,
                       marker=mk, color=REF_INK, edgecolor=SURFACE, linewidths=1.2,
                       zorder=4, label="Week 1 reference" if r.strategy == "small alone" else None)
            anns.append(ax.annotate(f"{r.strategy}\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
                                    (r.mean_cost, r.accuracy), textcoords="offset points",
                                    xytext=(13, 8), fontsize=7.5, color=INK2,
                                    linespacing=1.3))
            xy.append((r.mean_cost, r.accuracy))

        for name, nice, colour, ls in CURVES:
            c = cur[(cur.dataset == ds) & (cur.c_b == 5.0) & (cur.router == name)]
            if c.empty:
                continue
            c = c.sort_values("mean_cost")
            ax.plot(c.mean_cost, c.accuracy, color=colour, linewidth=2.0, linestyle=ls,
                    zorder=5, label=nice, solid_capstyle="round")
            ax.scatter(c.mean_cost, c.accuracy, s=12, color=colour, zorder=5,
                       edgecolor=SURFACE, linewidths=0.6)
            obstacles.extend(zip(c.mean_cost, c.accuracy))
            o = ops[(ops.dataset == ds) & (ops.c_b == 5.0) & (ops.router == name)]
            if not o.empty:
                o = o.iloc[0]
                ax.scatter([o.mean_cost], [o.accuracy], s=140, marker="D", color=colour,
                           edgecolor=SURFACE, linewidths=1.5, zorder=6)
                anns.append(ax.annotate(f"{nice} operating point\n{o.accuracy:.1f}%  ·  "
                                        f"{o.mean_cost:.0f}",
                                        (o.mean_cost, o.accuracy),
                                        textcoords="offset points", xytext=(11, -22),
                                        fontsize=7.5, color=INK2, linespacing=1.3))
                xy.append((o.mean_cost, o.accuracy))

        ax.set_xlabel("mean cost per question   (small tokens x 1  +  big tokens x 5)",
                      fontsize=9.5, color=INK2)
        ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
        ax.set_title(f"Router 2, Router 2+ and Router 3a - {NICE[ds]}", fontsize=12,
                     color=INK, pad=12, loc="left")
        lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi - lo) * 0.10, hi + (hi - lo) * 0.26)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi - lo) * 0.12, hi + (hi - lo) * 0.10)
        leg = ax.legend(frameon=False, fontsize=8.5, ncol=3,
                        bbox_to_anchor=(0.0, -0.22, 1.0, 0.10), loc="upper left",
                        borderaxespad=0.0)
        for t in leg.get_texts():
            t.set_color(INK2)
        fig.tight_layout(rect=(0, 0.17, 1, 1))
        fig.text(0.012, 0.015,
                 "Router 3 and Router 2+ are charged for every extra sample, whether or "
                 "not the question is sent on.\nWeek 1 handoff points are charged only "
                 "the prefix, so the reference points are not comparable on cost.",
                 fontsize=7.5, color=REF_INK, va="bottom", linespacing=1.4)
        separate(fig, ax, anns, xy + obstacles)
        out = PLOTS / f"w2b_cost_accuracy_{ds}.png"
        fig.savefig(out, facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
