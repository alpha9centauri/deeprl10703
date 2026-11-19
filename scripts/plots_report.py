"""Figures for the midpoint report's gateway section.

Five figures, each from a committed table so the report and the tables cannot
disagree:

  w5_report_gateway_stack     what the gateway is, drawn rather than described
  w5_report_ceiling           cost against accuracy beside the per-question ceiling
  w5_report_budget_curve      accuracy against the weighted budget
  w5_report_drift             the same policy run twice, eight times over
  w5_report_sensitivity       how many questions routing can even affect

Colours are slots 1-3 of the data-viz reference categorical palette, reused from
plots.py, which validated them. Where a panel needs more than three series the
extra ones take line style rather than a new hue, so identity never rests on a
colour the validator has not seen.

Every cost here is the budgeted gateway accounting, weighted emitted worker tokens
excluding controller, prefill and loading. The unbudgeted Week 5 baselines price a
question differently and are not drawn on these axes.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, TABLES
from gateway_compare import envelope
from plots import GRID, INK, INK2, S1, S2, S3, SURFACE, separate, style

REF_INK = "#8a887f"
LEADER = {"arrowstyle": "-", "color": GRID, "linewidth": 0.7, "shrinkA": 0,
          "shrinkB": 4}
NICE = {"gsm8k": "GSM8K", "math": "MATH"}
SHORT = {"small": "1.5B", "medium": "3B", "large": "7B",
         "gw2": "Laya 2", "gw3": "Laya 3", "gw3-initial": "Laya 3, once",
         "conf2": "conf 2", "conf3": "conf 3"}
WORKERS = ("small", "medium", "large")


def read(name):
    path = TABLES / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def tail(condition):
    return condition.split("-", 2)[2]


def legend_above(ax, ncol):
    leg = ax.legend(frameon=False, fontsize=8, ncol=ncol, borderaxespad=0.0,
                    bbox_to_anchor=(0.0, 1.0, 1.0, 0.1), loc="lower left")
    for t in leg.get_texts():
        t.set_color(INK2)


def gateway_stack():
    """A picture of the thing, since the report describes it in prose only."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 100)
    ax.set_ylim(3, 47)
    ax.axis("off")

    def box(x, y, w, h, text, color, fill=False, fontsize=8.5):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.6",
            facecolor=color if fill else SURFACE, edgecolor=color,
            linewidth=1.4, zorder=3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, color=SURFACE if fill else INK, zorder=4,
                linespacing=1.4)

    def arrow(x0, y0, x1, y1, rad=0.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     connectionstyle=f"arc3,rad={rad}",
                                     mutation_scale=9, color=REF_INK,
                                     linewidth=1.1, zorder=2))

    box(1, 20, 15, 10, "question", REF_INK)
    box(24, 20, 21, 10, "controller\n(CPU, no labels)", S1)
    box(61, 36, 24, 9, "1.5B worker\ncost 1 a token", S1, fontsize=8)
    box(61, 21, 24, 9, "3B worker\ncost 2 a token", S2, fontsize=8)
    box(61, 6, 24, 9, "7B worker\ncost 5 a token", S3, fontsize=8)

    arrow(16.5, 25, 23.5, 25)
    for y in (40.5, 25.5, 10.5):
        arrow(45.5, 26, 60.5, y)
    arrow(60.5, 7.5, 45.5, 22.5, rad=0.38)

    ax.text(54, 30.8, "picks one", fontsize=7.5, color=REF_INK, ha="center")
    ax.text(50, 14.0, "256 tokens and\ntheir mean logprob", fontsize=7.5,
            color=REF_INK, ha="center", va="top", linespacing=1.4)
    ax.set_title("The gateway: one question, three workers, one budget in weighted tokens",
                 fontsize=11, color=INK, loc="left", pad=6)

    fig.subplots_adjust(bottom=0.26, top=0.88)
    fig.text(0.012, 0.03,
             "The controller is re-asked every 256 tokens and may switch workers "
             "mid-answer. A question stops when the\nanswer ends, when the 2,048 token "
             "cap is hit, or when the 2,048 weighted units are spent, which buys 2,048\n"
             "tokens from the 1.5B, 1,024 from the 3B or 409 from the 7B.",
             fontsize=7.5, color=INK2, va="bottom", linespacing=1.6)
    out = PLOTS / "w5_report_gateway_stack.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def ceiling_panels():
    """Every stage 1 policy against the per-question ceiling, with its interval.

    A cost-accuracy scatter was the obvious frame and it does not work here: five of
    the eight policies sit within 150 cost units and 5 accuracy points of each other,
    so the labels collide whatever the offsets. Rows carry the same information
    without overlapping, and they have room for the bootstrap interval, which is the
    thing a reader most needs to see on 100 questions.
    """
    ceil = read("w5_s1_routing_ceiling")
    if ceil is None:
        print("skipping the ceiling figure: no w5_s1_routing_ceiling.csv")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)

    for ax, ds in zip(axes, ("math", "gsm8k")):
        style(ax)
        gate = read(f"w5_s1b_{ds}_gateway_ci").sort_values("achieved_mean_cost")
        gate = gate.iloc[::-1].reset_index(drop=True)
        head = ceil[ceil.dataset == ds].iloc[0]

        ax.axvline(head.ceiling_accuracy, color=S3, linewidth=1.6, zorder=2)
        ax.annotate(f"ceiling {head.ceiling_accuracy:.0f} at cost "
                    f"{head.oracle_mean_cost:.0f}",
                    (head.ceiling_accuracy, len(gate) - 0.3),
                    textcoords="offset points", xytext=(-6, 0), ha="right",
                    fontsize=7.5, color=S3)

        for r in gate.itertuples():
            name = tail(r.condition)
            color = S1 if name in WORKERS else S2
            ax.plot([r.ci_low, r.ci_high], [r.Index, r.Index], color=color,
                    linewidth=2.0, solid_capstyle="butt", zorder=3)
            ax.scatter(r.accuracy, r.Index, s=46, color=color, edgecolor=SURFACE,
                       linewidths=1.2, zorder=4)
            ax.annotate(f"{r.accuracy:.0f}  ({r.achieved_mean_cost:.0f})",
                        (1.0, r.Index), xycoords=("axes fraction", "data"),
                        textcoords="offset points", xytext=(4, -3), fontsize=7,
                        color=INK2, annotation_clip=False)

        ax.set_yticks(range(len(gate)))
        ax.set_yticklabels([SHORT[tail(c)] for c in gate.condition], fontsize=8)
        ax.set_ylim(-0.8, len(gate) - 0.2)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.04)
        ax.set_xlabel("accuracy (%)", fontsize=8.5, color=INK2)
        ax.set_title(f"{NICE[ds]}, 100 dev questions", fontsize=9.5, color=INK,
                     loc="left", pad=6)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=S1, markeredgecolor=SURFACE,
                   markersize=7, label="one worker, every question"),
        plt.Line2D([], [], marker="D", linestyle="", color=S2, markeredgecolor=SURFACE,
                   markersize=6, label="gateway controller"),
        plt.Line2D([], [], color=S3, linewidth=1.8,
                   label="best worker per question, with hindsight"),
    ]
    leg = fig.legend(handles=handles, frameon=False, fontsize=8, ncol=3,
                     loc="upper center", bbox_to_anchor=(0.5, 1.02))
    for t in leg.get_texts():
        t.set_color(INK2)

    fig.subplots_adjust(top=0.80, bottom=0.26, wspace=0.80, right=0.90)
    fig.text(0.012, 0.015,
             "Bars are 95% paired bootstrap intervals; the number beside each row is "
             "accuracy and, in brackets, mean\nweighted cost. Budgeted gateway "
             "accounting, 2,048 units per question. On MATH the hindsight pick beats "
             "every\nreal policy while spending less than the 3B does.",
             fontsize=7, color=REF_INK, va="bottom", linespacing=1.6)
    out = PLOTS / "w5_report_ceiling.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def budget_curve(tag):
    curve = read(f"{tag}_budget_curve")
    if curve is None:
        print(f"skipping the budget curve figure: no {tag}_budget_curve.csv")
        return
    series = [("small", "1.5B", S1, "-", "o"), ("medium", "3B", S2, "-", "s"),
              ("large", "7B", S3, "-", "^"), ("gw3", "Laya 3", INK2, "--", "D"),
              ("conf3", "conf 3", INK2, ":", "v")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)

    for ax, ds in zip(axes, ("math", "gsm8k")):
        style(ax)
        block = curve[curve.dataset == ds]
        for cond, label, color, dash, marker in series:
            g = block[block.condition == cond].sort_values("budget")
            if g.empty:
                continue
            ax.plot(g["budget"], g["accuracy"], color=color, linestyle=dash,
                    linewidth=2.0, marker=marker, markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3,
                    label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024, 2048, 4096])
        ax.set_xticklabels(["1,024", "2,048", "4,096"])
        ax.set_xlabel("weighted budget per question", fontsize=8.5, color=INK2)
        ax.set_ylabel("accuracy (%)", fontsize=8.5, color=INK2)
        ax.set_ylim(0, 100)
        ax.set_title(f"{NICE[ds]}, 100 dev questions", fontsize=9.5, color=INK,
                     loc="left", pad=6)

    handles = [plt.Line2D([], [], color=c, linestyle=d, marker=m, markersize=5,
                          markeredgecolor=SURFACE, linewidth=2.0, label=label)
               for _, label, c, d, m in series]
    leg = fig.legend(handles=handles, frameon=False, fontsize=8, ncol=5,
                     loc="upper center", bbox_to_anchor=(0.5, 1.02))
    for t in leg.get_texts():
        t.set_color(INK2)

    fig.subplots_adjust(top=0.80, bottom=0.26, wspace=0.26)
    fig.text(0.012, 0.015,
             "The 2,048 token cap and the 4,096 context are fixed at every budget, so at "
             "4,096 units the 1.5B and 3B are\nbound by the cap and not by the budget: "
             "their curves saturate by construction. Only the 7B is budget bound\nacross "
             "the whole range, and it is the only curve that moves.",
             fontsize=7, color=REF_INK, va="bottom", linespacing=1.6)
    out = PLOTS / "w5_report_budget_curve.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def drift(tag):
    table = read(f"{tag}_replicate_drift")
    if table is None:
        print(f"skipping the drift figure: no {tag}_replicate_drift.csv")
        return
    table = table.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.5), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.axvline(0, color=GRID, linewidth=1.2, zorder=1)

    for i, r in table.iterrows():
        color = S2 if r.resolved_at_05 else S1
        ax.plot([r.ci_low, r.ci_high], [i, i], color=color, linewidth=2.0, zorder=3,
                solid_capstyle="butt")
        ax.scatter(r["diff"], i, s=48, color=color, edgecolor=SURFACE,
                   linewidths=1.2, zorder=4)
        if r.resolved_at_05:
            ax.annotate("resolved", (r.ci_high, i), textcoords="offset points",
                        xytext=(6, -3), fontsize=7, color=S2)

    ax.set_yticks(range(len(table)))
    ax.set_yticklabels([SHORT[tail(p)] for p in table.policy], fontsize=8)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + (hi - lo) * 0.10)
    ax.set_xlabel("accuracy of the second run minus the first (points)", fontsize=8.5,
                  color=INK2)
    ax.set_title("The same MATH policy, run twice, with identical flags and questions",
                 fontsize=10.5, color=INK, loc="left", pad=6)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="-", color=S1, markeredgecolor=SURFACE,
                   markersize=7, linewidth=2.0, label="interval covers zero"),
        plt.Line2D([], [], marker="o", linestyle="-", color=S2, markeredgecolor=SURFACE,
                   markersize=7, linewidth=2.0,
                   label="interval misses zero, and is a false positive"),
    ]
    leg = fig.legend(handles=handles, frameon=False, fontsize=8, ncol=2,
                     loc="upper center", bbox_to_anchor=(0.5, 1.01))
    for t in leg.get_texts():
        t.set_color(INK2)

    fig.subplots_adjust(top=0.80, bottom=0.22)
    fig.text(0.012, 0.015,
             "Bars are 95% paired bootstrap intervals on the difference between a policy "
             "and itself, so every interval\nthat misses zero is a false positive. Two of "
             "eight miss it, at a nominal 5%.",
             fontsize=7, color=REF_INK, va="bottom", linespacing=1.6)
    out = PLOTS / "w5_report_drift.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def sensitivity():
    ceil = read("w5_s1_routing_ceiling")
    if ceil is None:
        print("skipping the sensitivity figure: no w5_s1_routing_ceiling.csv")
        return
    fig, ax = plt.subplots(figsize=(7.2, 2.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(False)

    rows = [ceil[ceil.dataset == ds].iloc[0] for ds in ("gsm8k", "math")]
    bands = [("all three workers right", S1), ("routing can decide this", S2),
             ("no worker right", S3)]
    for i, head in enumerate(rows):
        shares = [100 * head.unanimous_rate,
                  100 * (1 - head.unanimous_rate - head.none_right_rate),
                  100 * head.none_right_rate]
        left = 0.0
        for (label, color), share in zip(bands, shares):
            ax.barh(i, share - 0.4, left=left, height=0.52, color=color,
                    edgecolor=SURFACE, linewidth=0, zorder=3,
                    label=label if i == 0 else None)
            if share > 8:
                ax.annotate(f"{share:.0f}%", (left + share / 2, i), ha="center",
                            va="center", fontsize=8, color=SURFACE, zorder=4)
            else:
                ax.annotate(f"{share:.0f}%", (left + share / 2, i + 0.34), ha="center",
                            fontsize=7.5, color=INK2, zorder=4)
            left += share

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["GSM8K", "MATH"], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the 100 dev questions (%)", fontsize=8.5, color=INK2)
    ax.set_title("How many questions a router could possibly change", fontsize=10.5,
                 color=INK, loc="left", pad=22)
    legend_above(ax, 3)
    fig.tight_layout()
    out = PLOTS / "w5_report_sensitivity.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--curve-tag", default="w5_s2",
                    help="table prefix for the budget curve, w5_s2_partial while it runs")
    ap.add_argument("--drift-tag", default="w5_s2")
    args = ap.parse_args()

    PLOTS.mkdir(parents=True, exist_ok=True)
    gateway_stack()
    ceiling_panels()
    budget_curve(args.curve_tag)
    drift(args.drift_tag)
    sensitivity()


if __name__ == "__main__":
    main()
