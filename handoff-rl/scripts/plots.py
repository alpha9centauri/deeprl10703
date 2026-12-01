"""Step 9 plots. CPU only, reads tables/ written by analyze.py.

Colors are slots 1-3 of the data-viz reference categorical palette, validated with
that skill's validator before use:
  scatter, slots 1-2, --pairs all --mode light : ALL CHECKS PASS
  bars,    slots 1-3, adjacent  --mode light   : PASS, with a contrast WARN on aqua
                                                 (2.74:1), relieved by the visible
                                                 value label on every bar plus the
                                                 table view in tables/math500_by_level.csv
Light surface only: these are PNGs for a report, not a theme-aware page.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, TABLES

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#dedcd6"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"

ORDER = ["small alone", "handoff 25%", "handoff 50%", "handoff 75%", "big alone"]
NICE = {"gsm8k": "GSM8K (1319 questions)", "math500": "MATH-500 (500 questions)"}


def separate(fig, ax, anns, pts_xy, limit=150, step=4, radius=10):
    """Nudge labels in display space until they clear each other and the markers.

    The handoff points can land close together - three cuts of the same model on
    the same questions - so a fixed offset stacks their labels; and a label can
    also run straight through a *different* strategy's marker, which is what
    happened to "handoff 25%" and the big-alone point on GSM8K. Both kinds of
    collision are resolved here by pushing the offending label down, so the figure
    does not depend on the data being well spread.
    """
    fig.canvas.draw()
    for _ in range(limit):
        boxes = [a.get_window_extent() for a in anns]
        moved = False
        for i in range(len(anns)):            # label against label
            for j in range(i + 1, len(anns)):
                if boxes[i].overlaps(boxes[j]):
                    lo = i if boxes[i].y0 <= boxes[j].y0 else j
                    ox, oy = anns[lo].xyann
                    anns[lo].xyann = (ox, oy - step)
                    moved = True
        disp = ax.transData.transform(pts_xy)
        for i, a in enumerate(anns):          # label against someone else's marker
            b = boxes[i]
            for k, (mx, my) in enumerate(disp):
                if k == i:
                    continue
                if b.x0 - radius < mx < b.x1 + radius and b.y0 - radius < my < b.y1 + radius:
                    ox, oy = a.xyann
                    a.xyann = (ox, oy - step)
                    moved = True
                    break
        if not moved:
            return
        fig.canvas.draw()
    print("  warning: label separation did not converge; check the figure")


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3, width=0.8)


def cost_accuracy(points):
    for ds, g in points.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=200)
        fig.patch.set_facecolor(SURFACE)
        style(ax)

        strat = g[g["strategy"].isin(ORDER)].set_index("strategy").loc[ORDER].reset_index()
        ceil = g[g["strategy"] == "best-case ceiling"]

        ax.scatter(
            strat["mean_cost"], strat["accuracy"],
            s=110, color=S1, edgecolor=SURFACE, linewidths=1.6, zorder=3,
            label="measured strategy",
        )
        ax.scatter(
            ceil["mean_cost"], ceil["accuracy"],
            s=320, marker="*", color=S2, edgecolor=SURFACE, linewidths=1.2, zorder=4,
            label="best-case ceiling (oracle pick)",
        )

        # Every point is directly labelled, so identity never rests on color alone.
        # Labels alternate above and below the marker in order of increasing cost:
        # the handoff points can sit close together, and a fixed offset collides.
        pts = pd.concat([strat, ceil]).sort_values("mean_cost").reset_index(drop=True)
        anns = []
        for i, r in pts.iterrows():
            anns.append(ax.annotate(
                f"{r['strategy']}\n{r['accuracy']:.1f}%  ·  cost {r['mean_cost']:.0f}",
                (r["mean_cost"], r["accuracy"]),
                textcoords="offset points", xytext=(10, 8 if i % 2 == 0 else -24),
                fontsize=8, color=INK2, linespacing=1.35,
            ))

        ax.set_xlabel("mean cost per question   (small tokens x 1  +  big tokens x 5)",
                      fontsize=9.5, color=INK2)
        ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
        ax.set_title(f"Accuracy vs cost - {NICE[ds]}", fontsize=12, color=INK, pad=30, loc="left")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - (hi - lo) * 0.06, hi + (hi - lo) * 0.26)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.12)
        # the legend sits above the plot area: inside it, it covered a data point
        leg = ax.legend(frameon=False, fontsize=9, ncol=2,
                        bbox_to_anchor=(0.0, 1.00, 1.0, 0.09), loc="lower left",
                        mode=None, borderaxespad=0.0)
        for t in leg.get_texts():
            t.set_color(INK2)
        fig.tight_layout()
        # after the limits and tight_layout, never before: both change the
        # data-to-display mapping and would undo any separation done earlier
        separate(fig, ax, anns, pts[["mean_cost", "accuracy"]].to_numpy())
        out = PLOTS / f"cost_accuracy_{ds}.png"
        fig.savefig(out, facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {out}")


def by_level(lv):
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    x = range(len(lv))
    w = 0.25
    series = [("small_alone", "small alone", S1),
              ("big_alone", "big alone", S2),
              ("handoff_50", "handoff 50%", S3)]
    for k, (col, label, color) in enumerate(series):
        pos = [i + (k - 1) * (w + 0.015) for i in x]
        ax.bar(pos, lv[col], width=w, color=color, label=label,
               edgecolor=SURFACE, linewidth=0.8, zorder=3)
        # a visible value on every bar: this is the relief for aqua's 2.74:1 contrast
        for p, v in zip(pos, lv[col]):
            ax.annotate(f"{v:.0f}", (p, v), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"Level {int(l)}\n(n={n})" for l, n in zip(lv["level"], lv["n"])])
    ax.set_xlabel("MATH-500 difficulty level", fontsize=9.5, color=INK2)
    ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy by MATH-500 difficulty level", fontsize=12, color=INK, pad=30,
                 loc="left")
    # above the plot area, so it cannot sit on top of a tall bar or its value label
    leg = ax.legend(frameon=False, fontsize=9, ncol=3,
                    bbox_to_anchor=(0.0, 1.00, 1.0, 0.09), loc="lower left",
                    borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    out = PLOTS / "accuracy_by_math500_level.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    cost_accuracy(pd.read_csv(TABLES / "strategy_points.csv"))
    by_level(pd.read_csv(TABLES / "math500_by_level.csv"))


if __name__ == "__main__":
    main()
