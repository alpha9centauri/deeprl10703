"""Render the comparison figure and the LaTeX results table from the published estimates."""

import csv

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from evaluate import HERE, SPLITS


def read_rows(name):
    with (HERE / "results" / f"{name}.csv").open() as file:
        return list(csv.DictReader(file))


def main():
    effects = {(r["population"], r["first"], r["second"]): r for r in read_rows("contrasts")}
    estimates = {(r["population"], r["system"]): r for r in read_rows("operating-points")}
    mpl.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 9, "axes.spines.right": False,
        "axes.spines.top": False, "pdf.fonttype": 42, "axes.labelsize": 9,
    })
    groups = [
        [("rl_gateway", "random", "Gateway"), ("rl_handoff", "random", "Handoff"),
         ("rl_combined", "random", "Combined")],
        [("rl_combined", "rl_gateway", "vs. gateway"), ("rl_combined", "supervised_combined", "vs. supervised combined")],
    ]
    palette = ("#216581", "#a35d19", "#273750")
    markers = ("o", "^", "s")
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.28), sharey=True, layout="constrained")
    for ax, group, title in zip(axes, groups, ("(a) Gain over random routing", "(b) Added value of the combined policy"), strict=True):
        ax.set_title(title, loc="left", fontsize=10, pad=11)
        ax.axvline(0, color="#666666", linewidth=0.8, linestyle="--", zorder=0)
        for boundary in (0.5, 1.5, 2.5):
            ax.axhline(boundary, color="#e1e1e1", linewidth=0.55, zorder=0)
        for j, ((first, second, label), offset) in enumerate(zip(group, np.linspace(-0.21, 0.21, len(group)), strict=True)):
            records = [effects[(pop, first, second)] for pop in SPLITS]
            point, lo, hi = np.array([[float(r[k]) * 100 for k in ("difference", "ci_low", "ci_high")] for r in records]).T
            ax.errorbar(point, np.arange(len(SPLITS)) + offset, xerr=[point - lo, hi - point],
                        color=palette[j], marker=markers[j], linestyle="none", capsize=2.0,
                        elinewidth=1.05, markersize=4.0, label=label)
        ax.set_xlabel("Accuracy difference (percentage points)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False, ncol=len(group),
                  columnspacing=0.7, handletextpad=0.35, fontsize=8)
    axes[0].set_yticks(np.arange(len(SPLITS)), [f"{label}\n($n$ = {int(estimates[(key, 'random')]['n']):,})"
                        for key, (label, _, _) in SPLITS.items()], fontsize=8)
    axes[0].set_ylim(3.47, -0.47)
    axes[0].set_xlim(-1.35, 5)
    axes[1].set_xlim(-2.9, 2)
    fig.savefig(HERE / "figures/paired-routing.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(HERE / "figures/paired-routing.png", dpi=240)
    plt.close(fig)

    def percent(pop, system):
        return 100 * float(estimates[(pop, system)]["accuracy"])

    lines = [
        r"% Requires booktabs.", r"\begin{table}[t]", r"\centering",
        r"\caption{Accuracy (\%) at 56.5\% of direct 7B output cost. The final column gives the combined policy's gain over random routing in percentage points, with a paired pointwise 95\% bootstrap interval. Each RL estimate averages five seeds.}",
        r"\label{tab:worker-state-router}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r"Population & $n$ & Random & Gateway & Handoff & Combined & Gain [95\% CI] \\", r"\midrule",
    ]
    for pop, (label, _, _) in SPLITS.items():
        n = int(estimates[(pop, "random")]["n"])
        accuracies = [f"{percent(pop, mode):.2f}" for mode in ("random", "rl_gateway", "rl_handoff", "rl_combined")]
        effect = effects[(pop, "rl_combined", "random")]
        diff, lo, hi = (100 * float(effect[k]) for k in ("difference", "ci_low", "ci_high"))
        lines.append(" & ".join([label, f"{n:,}", *accuracies, f"${diff:+.2f}\\;[{lo:+.2f}, {hi:+.2f}]$"]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (HERE / "results/accuracy.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
