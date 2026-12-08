"""Draw the video deck's figures into slides/figures/.

    experiments/rl_cooperation/.venv/bin/python slides/make_slide_figures.py

Reuses the poster's figure code and style (poster/make_figures.py) for the figures the two
share, and adds the two the poster does not have: the oracle hook and Carpenter's
RL decision-model router. Numbers come from result files, none typed by hand.
"""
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
    """Accuracy and cost of each model alone against the oracle, test, λ = 0.3."""
    s = pd.read_csv(mf.FULL / "e1_summary.csv")
    t = s[(s.split == "test") & (s["lambda"] == mf.LAM)].set_index("policy")
    big = t.loc["7B alone", "mean_cost"]
    rows = [("Small model alone", "1.5B alone", BLUE), ("Large model alone", "7B alone", GRAY),
            ("Ideal model selection (oracle)", "oracle", RED)]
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
    ax.set_xlabel("MATH test accuracy (%)")
    ax.grid(axis="y", visible=False)
    mf.save(fig, "hook")


def rq1_signal():
    """Carpenter's RL decision-model router on MATH test: each decision point minus random routing at equal cost."""
    c = pd.read_csv(INPUTS / "carpenter_worker_state_contrasts.csv")
    c = c[(c.population == "math") & (c.second == "random")].set_index("first")
    rows = [("Route before answering", "rl_gateway", RED), ("Route after 256 tokens", "rl_handoff", BLUE),
            ("Route at both stages", "rl_combined", BLUE)]
    fig, ax = plt.subplots(figsize=(8.4, 4.0), layout="constrained")
    y = np.array([2.2, 1.1, 0.0])
    for yi, (label, key, color) in zip(y, rows):
        m, lo, hi = (100 * c.loc[key, k] for k in ("difference", "ci_low", "ci_high"))
        mf.ci_dot(ax, m, yi, lo, hi, color)
        ax.text(hi + 0.12, yi, f"{m:+.2f}", va="center", fontsize=MIN, fontweight="bold")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=26)
    ax.axvline(0, color=SOFT, linewidth=2)
    ax.set_xlim(-0.3, 4.0)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(-0.6, 2.8)
    ax.set_xlabel("Accuracy gain (pp) over\nequal-cost random routing")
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
    rows = [("Question-based routing", *est(e1["A1_minus_small_alone"]), BLUE),
            ("Confidence-based\noptimal stopping", *est(e1["S3_minus_small_alone"]), RED),
            ("GRPO handoff", grpo.mean(), grpo.mean() - half, grpo.mean() + half, BLUE),
            ("Small-model\nhidden-state classifier", *(probe["outcome1_hidden_minus_never"][k] for k in ("mean", "lo", "hi")), BLUE),
            ("Both models'\nhidden-state classifiers", *(partner["P1_cascade_minus_never"][k] for k in ("mean", "lo", "hi")), BLUE),
            ("Ideal model\nselection (oracle)", 100 * (test["oracle"] - never), None, None, GRAY)]
    fig, ax = plt.subplots(figsize=(8.6, 6.2), layout="constrained")
    y = np.arange(len(rows))[::-1]
    for yi, (label, m, lo, hi, color) in zip(y, rows):
        ax.barh(yi, m, height=0.6, color=color, zorder=2)
        if lo is not None:
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=2.2, capsize=6, zorder=3)
        edge = max(0, m, hi if hi is not None else m)
        ax.text(edge + 0.4, yi, f"{m:+.1f}".replace("-", "−"), va="center", fontsize=MIN, fontweight="bold")
    ax.axvline(0, color=SOFT, linewidth=2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=23)
    ax.set_xlabel("Reward gain over using\nonly the small model")
    ax.set_xlim(-2.6, 21)
    ax.grid(axis="y", visible=False)
    mf.save(fig, "rq3_ladder")


def rq2_seeds():
    """The poster's reseed figure with plain-language run labels."""
    seeds = pd.read_csv(mf.INPUTS / "chandra_final6_seeds.csv")
    seeds = seeds[seeds.dataset == "math"]
    across = json.loads((mf.INPUTS / "carpenter_comparison_results.json").read_text())["across_seeds_pp"]["all"]
    original = seeds[seeds.seed.astype(str).str.contains("original")].iloc[0]
    fresh = seeds[~seeds.seed.astype(str).str.contains("original")]
    rows = [("Original run", original)] + [(f"Repeat run {k + 1}", r) for k, (_, r) in enumerate(fresh.iterrows())]
    fig, ax = plt.subplots(figsize=(8.0, 4.4), layout="constrained")
    y = np.arange(len(rows) + 1)[::-1] * 0.9
    for yi, (name, r) in zip(y, rows):
        lo, hi = (float(x) for x in r.excess_ci95.strip("[]").split(","))
        mf.ci_dot(ax, r.excess, yi, lo, hi, RED if lo > 0 else GRAY)
    lo, hi = across["ci95"]
    mf.ci_dot(ax, across["mean"], y[-1], lo, hi, INK)
    ax.set_yticks(y, [r[0] for r in rows] + ["Average across 4 runs"])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.axvline(0, color=SOFT, linewidth=2)
    ax.set_xlabel("Accuracy gain (pp) over\nsame-rate random handoff")
    ax.grid(axis="y", visible=False)
    mf.save(fig, "rq2_seeds")


def rq3_shared():
    """The poster's difficulty-fifths figure with plain-language labels."""
    from analyze import Probe, load as load_probe
    tr, te = load_probe("train"), load_probe("test")
    ps = Probe(0.001).fit(tr[1][0][:, 2], tr[0].small_correct.astype(int))(te[1][0][:, 2])
    s, l = np.asarray(te[0].small_correct).astype(int), np.asarray(te[0].large_correct).astype(int)
    d = pd.DataFrame({"f": pd.qcut(-ps, 5, labels=False), "resc": (s == 0) & (l == 1), "both": (s == 0) & (l == 0)})
    d = d.groupby("f").mean().mul(100)
    fig, a = plt.subplots(figsize=(8.4, 4.9), layout="constrained")
    x = np.arange(5)
    a.bar(x, d.resc, width=0.62, color=RED, zorder=2)
    a.bar(x, d.both, bottom=d.resc, width=0.62, color=GRAY, zorder=2)
    for xi, r, b in zip(x, d.resc, d.both):
        if r >= 12:
            a.text(xi, r / 2, f"{r:.0f}%", ha="center", va="center", fontsize=MIN, color="white", fontweight="bold")
        if b >= 12:
            a.text(xi, r + b / 2, f"{b:.0f}%", ha="center", va="center", fontsize=MIN, color="white", fontweight="bold")
    a.text(-0.4, 90, "Small model fails, large model succeeds", color=RED, fontsize=22, fontweight="bold", va="top")
    a.text(-0.4, 79, "Both models fail", color=SOFT, fontsize=22, fontweight="bold", va="top")
    a.set_xticks(x, ["Easiest", "2", "3", "4", "Hardest"])
    a.set_xlabel("Questions grouped by\npredicted difficulty")
    a.set_ylabel("Small model\nfailure rate (%)")
    a.set_ylim(0, 92)
    a.set_yticks([0, 25, 50, 75])
    a.tick_params(axis="x", length=0)
    a.grid(axis="x", visible=False)
    mf.save(fig, "rq3_shared")


def rq3_partners():
    """Each partner's accuracy gain over random handoff at equal cost; failure correlation under its name."""
    p = pd.read_csv(mf.FULL / "partners_pairings.csv")
    p = p[(p["lambda"] == mf.LAM) & p.pairing.str.startswith("self+")].sort_values("accuracy_minus_blind_mix_equal_cost")
    names = {"self+7B": "Qwen 7B", "self+deepseek": "DeepSeek-Math 7B", "self+code": "7B with Python"}
    fig, ax = plt.subplots(figsize=(7.6, 5.0), layout="constrained")
    y = np.arange(len(p))
    ax.barh(y, p.accuracy_minus_blind_mix_equal_cost, height=0.55, zorder=2,
            color=[RED if k == "self+code" else GRAY for k in p.pairing])
    for yi, v in zip(y, p.accuracy_minus_blind_mix_equal_cost):
        ax.text(v + 0.15, yi, f"+{v:.1f}", va="center", fontsize=28, fontweight="bold", color=INK)
    ax.set_yticks(y, [f"{names[k]}\nFailure correlation {phi:.2f}" for k, phi in zip(p.pairing, p.phi_with_self)])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=24)
    ax.axvline(0, color=SOFT, linewidth=2)
    ax.set_xlim(0, 6)
    ax.set_xlabel("Accuracy gain (pp) over\nequal-cost random handoff")
    ax.grid(axis="y", visible=False)
    mf.save(fig, "rq3_partners")


if __name__ == "__main__":
    mf.OUT.mkdir(exist_ok=True)
    # The poster's functions read their widths at call time; narrower widths make the same
    # 24 to 26 pt text larger relative to a slide.
    for f, w_rq, w_sub in ((mf.allocation, None, None), (mf.formula, None, None), (rq2_seeds, None, None),
                           (rq3_ladder, None, None), (rq3_shared, None, None), (rq3_partners, None, None),
                           (hook, None, None), (rq1_signal, None, None)):
        if w_rq:
            mf.W_RQ = w_rq
        if w_sub:
            mf.W_SUB = w_sub
        f()
        print("drew", f.__name__)
