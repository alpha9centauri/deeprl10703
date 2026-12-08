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
    rows = [("Small model alone", "1.5B alone", BLUE), ("Large model alone", "7B alone", GRAY),
            ("Perfect allocation", "oracle", RED)]
    labels = [f"{name}\n{100 * t.loc[key, 'mean_cost'] / big:.0f}% of large-model cost" for name, key, _ in rows]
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
    state = pd.read_csv(INPUTS / "carpenter_worker_state_contrasts.csv")
    state = state[(state.population == "math") & (state["first"] == "rl_gateway") & (state.second == "random")].iloc[0]
    rows = [("Question text:\nlinear router", 100 * old["paired_gap"], *(100 * v for v in old["ci95"]), BLUE),
            ("Question text:\nRL router", float(rl["difference_pp"]), float(rl["ci95_low_pp"]),
             float(rl["ci95_high_pp"]), BLUE),
            ("Small model's state:\nRL router", 100 * state.difference, 100 * state.ci_low, 100 * state.ci_high, RED)]
    fig, ax = plt.subplots(figsize=(9.0, 4.0), layout="constrained")
    y = np.array([2.2, 1.1, -0.1])
    for yi, (label, m, lo, hi, color) in zip(y, rows):
        mf.ci_dot(ax, m, yi, lo, hi, color)
        ax.text(hi + 0.15, yi, f"{m:+.2f}".replace("-", "−"), va="center", fontsize=MIN, fontweight="bold")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=MIN)
    ax.axvline(0, color=SOFT, linewidth=2)
    ax.set_xlim(-1.6, 4.6)
    ax.set_xticks([-1, 0, 1, 2, 3, 4])
    ax.set_ylim(-0.7, 2.8)
    ax.set_xlabel("points over random routing")
    ax.grid(axis="y", visible=False)
    mf.save(fig, "rq1_signal")


def rq3_ladder():
    """The poster's ladder, taller and with shorter labels, the best policy picked out against the oracle."""
    e1 = mf.load("e1_exploratory.json")["paired_test_reward"]
    probe, partner = mf.load("probe_tests.json"), mf.load("partner_tests.json")
    s = pd.read_csv(mf.FULL / "e1_summary.csv")
    test = s[(s.split == "test") & (s["lambda"] == mf.LAM)].set_index("policy").reward
    never = test["1.5B alone"]
    grpo = 100 * (np.array(mf.load("wave1_tests.json")["E2"]["e2-v3-l0.3"]["test_reward"]["runs"]) - never)
    half = 4.303 * grpo.std(ddof=1) / np.sqrt(3)
    est = lambda d: (d["diff_x100"], d["lo_x100"], d["hi_x100"])
    rows = [("Question classifier", *est(e1["A1_minus_small_alone"]), BLUE),
            ("Confidence policy", *est(e1["S3_minus_small_alone"]), RED),
            ("GRPO", grpo.mean(), grpo.mean() - half, grpo.mean() + half, BLUE),
            ("Hidden-state probe", *(probe["outcome1_hidden_minus_never"][k] for k in ("mean", "lo", "hi")), BLUE),
            ("Both models' probes", *(partner["P1_cascade_minus_never"][k] for k in ("mean", "lo", "hi")), BLUE),
            ("Perfect allocation", 100 * (test["oracle"] - never), None, None, GRAY)]
    fig, ax = plt.subplots(figsize=(8.2, 5.4), layout="constrained")
    y = np.arange(len(rows))[::-1]
    for yi, (label, m, lo, hi, color) in zip(y, rows):
        ax.barh(yi, m, height=0.6, color=color, zorder=2)
        if lo is not None:
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=2.2, capsize=6, zorder=3)
        edge = max(0, m, hi if hi is not None else m)
        ax.text(edge + 0.4, yi, f"{m:+.1f}".replace("-", "−"), va="center", fontsize=MIN, fontweight="bold")
    ax.axvline(0, color=SOFT, linewidth=2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=26)
    ax.set_xlabel("reward points over\nnever asking")
    ax.set_xlim(-2.6, 21)
    ax.grid(axis="y", visible=False)
    mf.save(fig, "rq3_ladder")


def rq3_partners():
    """Each partner's accuracy gain over random handoff at equal cost; failure similarity under its name."""
    p = pd.read_csv(mf.FULL / "partners_pairings.csv")
    p = p[(p["lambda"] == mf.LAM) & p.pairing.str.startswith("self+")].sort_values("accuracy_minus_blind_mix_equal_cost")
    names = {"self+7B": "Qwen 7B", "self+deepseek": "DeepSeek-Math 7B", "self+code": "Code-writing 7B"}
    fig, ax = plt.subplots(figsize=(7.6, 5.0), layout="constrained")
    y = np.arange(len(p))
    ax.barh(y, p.accuracy_minus_blind_mix_equal_cost, height=0.55, zorder=2,
            color=[RED if k == "self+code" else GRAY for k in p.pairing])
    for yi, v in zip(y, p.accuracy_minus_blind_mix_equal_cost):
        ax.text(v + 0.15, yi, f"+{v:.1f}", va="center", fontsize=28, fontweight="bold", color=INK)
    ax.set_yticks(y, [f"{names[k]}\nfailure similarity {phi:.2f}" for k, phi in zip(p.pairing, p.phi_with_self)])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=24)
    ax.axvline(0, color=SOFT, linewidth=2)
    ax.set_xlim(0, 6)
    ax.set_xlabel("accuracy points over random handoff")
    ax.grid(axis="y", visible=False)
    mf.save(fig, "rq3_partners")


if __name__ == "__main__":
    mf.OUT.mkdir(exist_ok=True)
    # The poster's functions read their widths at call time; narrower widths make the same
    # 24 to 26 pt text larger relative to a slide.
    for f, w_rq, w_sub in ((mf.allocation, None, None), (mf.formula, None, None), (mf.rq2_seeds, 8.0, None),
                           (rq3_ladder, None, None), (mf.rq3_shared, None, 8.4), (rq3_partners, None, None),
                           (hook, None, None), (rq1_signal, None, None)):
        if w_rq:
            mf.W_RQ = w_rq
        if w_sub:
            mf.W_SUB = w_sub
        f()
        print("drew", f.__name__)
