"""Week 5 plots: accuracy against weighted worker cost on the new splits.

New files; earlier weeks' plots are not overwritten.

Three layers, drawn only if their table exists. The blind mixture cloud is every
registered policy on the 0.25 simplex, with its upper envelope as a line, that
envelope being the control the gateway has to beat. The three standalone endpoints
are neutral reference marks identified by their own labels, not series. Gateway
conditions, once run, take slots 1-3 of the data-viz reference categorical palette
through plots.py, so colour means condition here and nothing else.

Costs on one figure share one accounting rule, which the subtitle names, because
the unbudgeted baselines and the budgeted gateway conditions do not price a
question the same way.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, TABLES
from gateway_compare import envelope
from plots import INK, INK2, S1, S2, S3, SURFACE, separate, style

REF_INK = "#8a887f"
NICE = {"gsm8k": "GSM8K", "math": "MATH"}
SLOTS = (S1, S2, S3)


def read(name):
    path = TABLES / f"w5_{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def main():
    base = read("baselines")
    if base is None:
        raise SystemExit("tables/w5_baselines.csv missing; run week5_baselines.py first")
    mixes = read("baseline_mixtures")
    gate = read("gateway_ci")
    PLOTS.mkdir(parents=True, exist_ok=True)

    for ds, g in base.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(8.6, 6.6), dpi=200)
        fig.patch.set_facecolor(SURFACE)
        style(ax)
        anns, pts = [], []

        if mixes is not None:
            m = mixes[mixes.dataset == ds]
            ax.scatter(m.expected_cost, m.expected_accuracy, s=26, color=S3, alpha=0.35,
                       edgecolor=SURFACE, linewidths=0.6, zorder=5,
                       label="blind mixtures (0.25 simplex)")
            curve = envelope(list(zip(m.index, m.expected_accuracy, m.expected_cost)))
            line = m.loc[[i for _, i in curve]].sort_values("expected_cost")
            ax.plot(line.expected_cost, line.expected_accuracy, color=S3, linewidth=2.0,
                    zorder=4, label="blind frontier")

        ax.scatter(g.mean_cost, g.accuracy, s=90, color=REF_INK, edgecolor=SURFACE,
                   linewidths=1.0, zorder=6, label="standalone endpoint")
        for _, r in g.iterrows():
            ax.errorbar(r.mean_cost, r.accuracy, yerr=r.ci_halfwidth, ecolor=REF_INK,
                        elinewidth=1.0, capsize=3, zorder=5)
            anns.append(ax.annotate(f"{r.model}\n{r.accuracy:.1f}%",
                                    (r.mean_cost, r.accuracy), textcoords="offset points",
                                    xytext=(13, 8), fontsize=8, color=INK2, linespacing=1.3))
            pts.append((r.mean_cost, r.accuracy))

        if gate is not None and (gate.dataset == ds).any():
            routed = gate[(gate.dataset == ds) & gate.standalone_worker.isna()]
            for colour, (_, r) in zip(SLOTS, routed.iterrows()):
                ax.scatter([r.achieved_mean_cost], [r.accuracy], s=150, marker="D",
                           color=colour, edgecolor=SURFACE, linewidths=1.6, zorder=7,
                           label=r.condition)
                anns.append(ax.annotate(f"{r.condition}\n{r.accuracy:.1f}%",
                                        (r.achieved_mean_cost, r.accuracy),
                                        textcoords="offset points", xytext=(9, -24),
                                        fontsize=8, color=INK2, linespacing=1.3))
                pts.append((r.achieved_mean_cost, r.accuracy))

        n = int(g.n.iloc[0])
        accounting = g.cost_accounting.iloc[0]
        ax.set_xlabel(f"mean weighted worker cost ({accounting})", fontsize=9.5, color=INK2)
        ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
        ax.set_title(f"Accuracy against cost - {NICE.get(ds, ds)} dev, {n} questions",
                     fontsize=12, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower right")
        separate(fig, ax, anns, pts)

        footnote = ("Bars are 95% paired bootstrap intervals. Blind mixtures are analytic "
                    "references computed from the\nstandalone outcomes, not runs. The "
                    "frontier drops policies that cost more and score less.")
        if gate is None:
            footnote += "\nNo gateway conditions in tables/ yet."
        fig.subplots_adjust(bottom=0.17)
        fig.text(0.012, 0.012, footnote, fontsize=7.5, color=REF_INK,
                 va="bottom", linespacing=1.5)

        out = PLOTS / f"w5_cost_accuracy_{ds}.png"
        fig.savefig(out, facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
