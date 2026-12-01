"""Draw the development operating points and frozen test contrasts from measured results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from protocol import load
from plots import INK, INK2, SURFACE, style


def write_figure(fig, path):
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def development(root):
    points = load(root / "dev-grid.json")
    registry = load(root / "freeze.json")
    fixed = {(p["family"], p["rule"]): p for p in points if p["rule"] in ("first", "second")}
    reference = fixed["A", "second"]

    def xy(p):
        return 100 * p["mean_cost"] / reference["mean_cost"], 100 * p["accuracy"]

    def line(ax, a, b, **kwargs):
        xs, ys = zip(xy(a), xy(b))
        ax.plot(xs, ys, **kwargs)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    style(ax)
    ax.axvline(80, color=INK2, ls=":", lw=1)
    ax.axhline(100 * reference["accuracy"] - 2, color=INK2, ls=":", lw=1, label="Quality and cost targets")
    line(ax, fixed["A", "first"], reference, color=INK2, ls="--", lw=1.5, label="Blind direct-model mixture")
    if ("B", "first") in fixed:
        line(ax, fixed["B", "first"], fixed["B", "second"], color="#a67522", ls="-.", lw=1.5,
             label="Random checkpoint switch")
    for family, label, color, marker in [("A", "Question only", "#205493", "o"),
                                          ("B", "Checkpoint", "#00766b", "s"),
                                          ("masked", "Checkpoint, prefix masked", "#815183", "^")]:
        coords = {xy(p) for p in points if p["family"] == family}
        if coords:
            xs, ys = zip(*sorted(coords))
            ax.scatter(xs, ys, s=23, c=color, marker=marker, label=label, zorder=3)
    ax.scatter(*xy(registry["primary"]), marker="*", s=195, facecolor="#ffbd38", edgecolor=INK,
               lw=1, label="Frozen policy", zorder=4)
    ax.set(xlabel="Mean weighted output cost (% of direct 7B)", ylabel="Accuracy (%)",
           title=f"Gateway policies on {registry['n_dev']} MATH development questions")
    ax.legend(fontsize=8, loc="best", frameon=True)
    write_figure(fig, root / "development-frontier")


def confirmation(root):
    report = load(root / "final-results.json")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained", sharey=True)
    for ax, key, threshold, scale, label in [
        (axes[0], "accuracy_gap", -2, 100, "Gateway − 7B accuracy (points)"),
        (axes[1], "cost_ratio", 80, 100, "Gateway cost (% of direct 7B)"),
    ]:
        style(ax)
        vals = [b[key] * scale for b in report["per_block"]]
        ax.scatter(vals, range(1, len(vals) + 1), color=INK2, s=32)
        stat = report["estimates"][key]
        lo, hi = [v * scale for v in stat["ci95"]]
        ax.hlines(0, lo, hi, color="#205493", lw=2.4)
        ax.scatter(stat["mean"] * scale, 0, color="#205493", marker="D", s=40)
        ax.axvline(threshold, color="#9a5619", ls="--", lw=1.3)
        ax.set_xlabel(label)
        ax.margins(x=.14, y=.18)
    axes[0].set_yticks(range(report["blocks"] + 1), ["Pooled (95% CI)", *[f"Block {b}" for b in range(report["blocks"])]])
    fig.suptitle(f"Frozen policy on {report['n']} shared MATH test questions")
    write_figure(fig, root / "confirmation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    args = parser.parse_args()
    development(args.freeze)
    if (args.freeze / "final-results.json").exists():
        confirmation(args.freeze)
