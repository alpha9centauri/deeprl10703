"""Draw the video deck's figures into slides/figures/.

    experiments/rl_cooperation/.venv/bin/python slides/make_slide_figures.py

Reuses the poster's figure code and style (poster/make_figures.py) for the figures the two
share, and adds the two the poster does not have: the oracle hook and Carpenter's
worker-informed router. Numbers come from result files, none typed by hand.
"""
import csv
import json
import textwrap
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "poster"))
import make_figures as mf

mf.OUT = HERE / "figures"


def save_tight(fig, name):
    """At slide widths some of the poster's x labels run past the figure edge: wrap them."""
    for ax in fig.axes:
        label = ax.xaxis.label
        if len(label.get_text()) > 34 and "\n" not in label.get_text():
            label.set_text(textwrap.fill(label.get_text(), 30))
    fig.savefig(mf.OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


mf.save = save_tight
INPUTS = HERE / "inputs"
RED, BLUE, GRAY, INK, SOFT, MIN = mf.RED, mf.BLUE, mf.GRAY, mf.INK, mf.SOFT, mf.MIN


def hook():
    """Accuracy and cost of each model alone against perfect allocation, test, λ = 0.3."""
    s = pd.read_csv(mf.FULL / "e1_summary.csv")
    t = s[(s.split == "test") & (s["lambda"] == mf.LAM)].set_index("policy")
    big = t.loc["7B alone", "mean_cost"]
    rows = [("Small LLM alone", "1.5B alone", BLUE), ("Large LLM alone", "7B alone", GRAY),
            ("Perfect allocation", "oracle", RED)]
    labels = [f"{name}\n{100 * t.loc[key, 'mean_cost'] / big:.0f}% of large-LLM cost" for name, key, _ in rows]
    fig, ax = plt.subplots(figsize=(9.0, 4.2), layout="constrained")
    y = np.arange(len(rows))[::-1]
    for yi, (label, key, color) in zip(y, rows):
        acc = t.loc[key, "accuracy"]
        ax.barh(yi, acc, height=0.6, color=color, zorder=2)
        ax.text(acc + 1.2, yi, f"{acc:.1f}%", va="center", fontsize=28, fontweight="bold", color=INK)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=MIN)
    ax.set_xlim(0, 100)
    ax.set_xlabel("test accuracy on MATH (%)")
    ax.grid(axis="y", visible=False)
    mf.save(fig, "hook")


def rq1_signal():
    """Each router minus random routing at equal cost, grouped by what the router reads."""
    old = json.loads((mf.INPUTS / "carpenter_comparison_results.json").read_text())["gateway"]["blind"]
    with open(INPUTS / "carpenter_gateway_rl_comparisons.csv") as f:
        rl = next(r for r in csv.DictReader(f) if r["first"] == "gateway" and r["second"] == "random")
    worker = {(c["first"], c["second"]): c
              for c in json.loads((INPUTS / "carpenter_worker_estimates.json").read_text())["comparisons"]}
    probe, probe_rl = worker["prior_gateway", "random"], worker["gateway", "random"]
    rows = [("Question text:\nlinear router", 100 * old["paired_gap"], *(100 * v for v in old["ci95"]), BLUE),
            ("Question text:\nRL-trained router", float(rl["difference_pp"]), float(rl["ci95_low_pp"]),
             float(rl["ci95_high_pp"]), BLUE),
            ("Small model's state:\nprobe", 100 * probe["difference"], *(100 * v for v in probe["ci95"]), RED),
            ("Small model's state:\nprobe + RL", 100 * probe_rl["difference"],
             *(100 * v for v in probe_rl["ci95"]), RED)]
    fig, ax = plt.subplots(figsize=(9.0, 4.6), layout="constrained")
    y = np.array([3.3, 2.2, 1.0, -0.1])
    for yi, (label, m, lo, hi, color) in zip(y, rows):
        mf.ci_dot(ax, m, yi, lo, hi, color)
        ax.text(hi + 0.15, yi, f"{m:+.2f}".replace("-", "−"), va="center", fontsize=MIN, fontweight="bold")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=MIN)
    ax.axvline(0, color=SOFT, linewidth=2)
    ax.set_xlim(-1.6, 4.6)
    ax.set_xticks([-1, 0, 1, 2, 3, 4])
    ax.set_ylim(-0.7, 3.9)
    ax.set_xlabel("points over random routing")
    ax.grid(axis="y", visible=False)
    mf.save(fig, "rq1_signal")


if __name__ == "__main__":
    mf.OUT.mkdir(exist_ok=True)
    # The poster's functions read their widths at call time; narrower widths make the same
    # 24 to 26 pt text larger relative to a slide.
    for f, w_rq, w_sub in ((mf.allocation, None, None), (mf.formula, None, None), (mf.rq2_seeds, 8.0, None),
                           (mf.rq3_ladder, None, 9.0), (mf.rq3_shared, None, 8.4), (mf.rq3_partners, None, 8.4),
                           (hook, None, None), (rq1_signal, None, None)):
        if w_rq:
            mf.W_RQ = w_rq
        if w_sub:
            mf.W_SUB = w_sub
        f()
        print("drew", f.__name__)
