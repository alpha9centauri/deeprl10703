"""The report's figures, from the committed results and the cached runs.

    .venv/bin/python figures/make_figures.py

Writes results/full/figures/fig*.png and .pdf, caption-free; captions live in
results/full/figures/CAPTIONS.md. Figure 3 refits the two question-only probes, which
needs data/probe/full.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import DATA, RESULTS

FULL = RESULTS / "full"
OUT = FULL / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
LAM = 0.3

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 5,
    "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def panel(ax, letter):
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontweight="bold", va="bottom", ha="right")


def load_json(name):
    return json.loads((FULL / name).read_text())


def ladder():
    """Gain over never asking at lambda 0.3, test, by what the decision sees."""
    e1 = load_json("e1_exploratory.json")["paired_test_reward"]
    probe, partner = load_json("probe_tests.json"), load_json("partner_tests.json")
    summary = pd.read_csv(FULL / "e1_summary.csv")
    test = summary[(summary.split == "test") & (summary["lambda"] == LAM)].set_index("policy").reward
    never = test["1.5B alone"]
    grpo = 100 * (np.array(load_json("wave1_tests.json")["E2"]["e2-v3-l0.3"]["test_reward"]["runs"]) - never)
    half = 4.303 * grpo.std(ddof=1) / np.sqrt(3)
    rows = [
        ("Question only (E1, A1)", e1["A1_minus_small_alone"]["diff_x100"],
         e1["A1_minus_small_alone"]["lo_x100"], e1["A1_minus_small_alone"]["hi_x100"]),
        ("Attempt logprobs (E1, S3)", e1["S3_minus_small_alone"]["diff_x100"],
         e1["S3_minus_small_alone"]["lo_x100"], e1["S3_minus_small_alone"]["hi_x100"]),
        ("GRPO-trained 1.5B (wave 1, V3)", grpo.mean(), grpo.mean() - half, grpo.mean() + half),
        ("1.5B hidden states (probe)", *(probe["outcome1_hidden_minus_never"][k] for k in ("mean", "lo", "hi"))),
        ("+ 7B's read of the question", *(partner["P1_cascade_minus_never"][k] for k in ("mean", "lo", "hi"))),
        ("+ 7B's read, consulting free", *(partner["free_consult_minus_never"][k] for k in ("mean", "lo", "hi"))),
        ("Hindsight oracle", 100 * (test["oracle"] - never), None, None),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    y = np.arange(len(rows))[::-1]
    for yi, (label, m, lo, hi) in zip(y, rows):
        color = GRAY if lo is None else BLUE
        ax.barh(yi, m, height=0.56, color=color, zorder=2)
        if lo is not None:
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.9,
                        capsize=2.5, zorder=3)
        edge = max(0, m, hi if hi is not None else m)
        ax.text(edge + 0.35, yi, f"{m:+.1f}".replace("-", "\u2212"), va="center", ha="left", fontsize=8, color=INK)
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Gain over never handing off (test reward × 100, λ = 0.3)")
    ax.set_xlim(-3, 19.5)
    ax.grid(axis="y", visible=False)
    save(fig, "fig1_information_ladder")


def difficulty():
    """Accuracy of each model, and the 7B's edge, by fifth of predicted 1.5B correctness."""
    d = pd.read_csv(FULL / "probe_diagnosis.csv")
    d = d[d.point == "end"]
    large_tokens = np.mean([json.loads(l)["gen_tokens"] for l in open(DATA / "full" / "scored_large_test.jsonl")])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.4})
    x = d.fifth.to_numpy()
    for col, color, name in (("large", ORANGE, "7B"), ("small", BLUE, "1.5B")):
        a.plot(x, 100 * d[col], color=color, marker="o", zorder=3)
        a.text(1, 100 * d[col].iloc[0] + 7, name, color=INK, ha="center", va="bottom", fontsize=8)
    a.set_xticks(x, ["1\nlikeliest\nto fail", "2", "3", "4", "5\nlikeliest\nto succeed"])
    a.set_xlim(0.7, 5.6)
    a.set_ylim(0, 105)
    a.set_ylabel("Accuracy on test (%)")
    a.set_xlabel("Fifth of the 1.5B's predicted correctness")
    a.legend(handles=[plt.Line2D([], [], color=ORANGE, marker="o", label="7B"),
                      plt.Line2D([], [], color=BLUE, marker="o", label="1.5B")], loc="lower right")
    panel(a, "a")

    edge = 100 * (d.large - d.small).to_numpy()
    b.bar(x, edge, width=0.62, color=ORANGE, zorder=2)
    for lam, style in ((0.1, (0, (2, 2))), (0.3, "-")):
        c = 100 * lam * 5 * large_tokens / 3101.376
        b.axhline(c, color=INK, linewidth=0.9, linestyle=style, zorder=3)
        b.text(5.45, c, f"handoff cost\nat λ = {lam}", va="center", ha="left", fontsize=7.5, color=INK2)
    b.set_xticks(x, ["1", "2", "3", "4", "5"])
    b.set_xlim(0.5, 5.5)
    b.set_ylim(0, 42)
    b.set_xlabel("Fifth of the 1.5B's predicted correctness")
    b.set_ylabel("7B's accuracy edge (points)")
    b.grid(axis="x", visible=False)
    panel(b, "b")
    save(fig, "fig2_difficulty_not_rescuability")


def shared_axis():
    """The two models' question-only predictions of their own success, coloured by rescuability."""
    sys.path.insert(0, str(ROOT / "probe"))
    from analyze import Probe, load
    from partner import load_partner
    tr, te = load("train"), load("test")
    ptr, pte = load_partner("train", tr[0].ids), load_partner("test", te[0].ids)
    ps = Probe(0.001).fit(tr[1][0][:, 2], tr[0].small_correct.astype(int))(te[1][0][:, 2])
    pl = Probe(0.001).fit(ptr[0][:, 2], tr[0].large_correct.astype(int))(pte[0][:, 2])
    resc = (te[0].small_correct == 0) & (te[0].large_correct == 1)
    rho = spearmanr(ps, pl)[0]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.scatter(ps[~resc], pl[~resc], s=5, color=GRAY, alpha=0.45, linewidths=0, label="not rescuable", zorder=2)
    ax.scatter(ps[resc], pl[resc], s=6, color=ORANGE, alpha=0.8, linewidths=0,
               label="rescuable (1.5B wrong, 7B right)", zorder=3)
    ax.set_xlabel("1.5B's predicted chance it is right")
    ax.set_ylabel("7B's predicted chance it is right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.text(0.03, 0.97, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2})
    ax.legend(loc="lower right", markerscale=2.5, handletextpad=0.3)
    save(fig, "fig3_shared_difficulty_axis")
    return rho


def cluster_ci(df, col, seed=20261202, n=2000):
    per_q = df.groupby("id")[col].agg(["sum", "count"])
    s, c = per_q["sum"].to_numpy(), per_q["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    return np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])


def handover():
    """E3: 7B accuracy by length of the handed-over partial, by mode."""
    t = pd.read_csv(FULL / "e3_prefixes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    modes = (("restart", BLUE, "restart"), ("continue", ORANGE, "continue"), ("draft", AQUA, "draft"))
    for ax, right, letter, title in ((axes[0], False, "a", "1.5B's full answer wrong"),
                                     (axes[1], True, "b", "1.5B's full answer right")):
        sub = t[t.small_correct == right]
        cuts = sorted(sub.cut.unique())
        for mode, color, name in modes:
            col = f"{mode}_correct"
            m = [100 * sub[sub.cut == c][col].mean() for c in cuts]
            ci = np.array([100 * cluster_ci(sub[sub.cut == c], col) for c in cuts])
            ax.fill_between(cuts, ci[:, 0], ci[:, 1], color=color, alpha=0.15, linewidth=0, zorder=2)
            ax.plot(cuts, m, color=color, marker="o", zorder=3, label=name)
            if not right:
                ax.text(cuts[-1] * 1.08, m[-1], name, va="center", fontsize=8, color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks(cuts, [str(c) for c in cuts])
        ax.minorticks_off()
        ax.set_xlim(100, 900)
        ax.set_xlabel("Tokens of the 1.5B's answer handed over")
        ax.text(0.5, 1.02, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=INK2)
        panel(ax, letter)
    axes[0].set_ylabel("7B accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[1].legend(loc="lower left")
    save(fig, "fig4_handover_mode")


def rollouts(run):
    steps = json.loads((DATA / "deep" / "wave1" / run / "rollout_stats.json").read_text())["steps"]
    return (np.array([s["handoffs"] / s["n"] for s in steps]), np.array([s["lam"] for s in steps]))


def smooth(x, w):
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def training():
    """Rollout handoff rate during GRPO at lambda 0.1: the pilot, then wave 1's three variants."""
    a1 = pd.read_csv(FULL / "e1_summary.csv")
    a1 = 100 * a1[(a1.policy == "A1") & (a1.split == "dev") & (a1["lambda"] == 0.1)].handoff_rate.iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for run, color, name in (("pilot-lr0.0001-l0.1", ORANGE, "lr 1e-4"), ("pilot-lr2e-05-l0.1", BLUE, "lr 2e-5")):
        h = 100 * rollouts(run)[0]
        a.plot(np.arange(len(h)), h, color=color, marker="o", markersize=3, label=name, zorder=3)
    a.set_xlabel("GRPO step (pilot)")
    a.set_ylabel("Rollouts that hand off (%)")
    a.legend(loc="center right")
    panel(a, "a")
    for v, color, name in (("v1", BLUE, "V1, token mean"), ("v2", ORANGE, "V2, sequence mean"),
                           ("v3", AQUA, "V3, decoupled credit")):
        h = np.mean([rollouts(f"e2-{v}-l0.1-s{s}")[0] for s in (0, 1, 2)], 0)
        b.plot(np.arange(len(h)), 100 * smooth(h, 10), color=color, label=name, zorder=3)
    b.set_xlabel("GRPO step (wave 1)")
    b.legend(loc="center right")
    panel(b, "b")
    for ax in (a, b):
        ax.axhline(a1, color=INK2, linewidth=0.9, linestyle=(0, (2, 2)), zorder=2)
    a.text(0.5, a1 + 1.5, "best question-only policy (E1)", ha="left", va="bottom", fontsize=7.5, color=INK2)
    a.set_ylim(0, 80)
    save(fig, "fig5_handoff_extinction")


def dual():
    """E6a: handoff rate and lambda under dual ascent, per budget and seed."""
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 3.8), sharex=True, sharey="row",
                             gridspec_kw={"hspace": 0.3, "wspace": 0.1})
    colors = (BLUE, ORANGE, AQUA)
    for j, b in enumerate((1000, 1800)):
        for s in (0, 1, 2):
            h, lam = rollouts(f"e6a-b{b}-s{s}")
            axes[0, j].plot(np.arange(len(h)), 100 * smooth(h, 3), color=colors[s], label=f"seed {s}", zorder=3)
            axes[1, j].plot(np.arange(len(lam)), lam, color=colors[s], zorder=3)
        axes[0, j].text(0.5, 1.03, f"budget B = {b:,}", transform=axes[0, j].transAxes, ha="center",
                        va="bottom", fontsize=8.5, color=INK2)
        axes[1, j].axhline(LAM, color=INK2, linewidth=0.9, linestyle=(0, (2, 2)), zorder=2)
        axes[1, j].set_xlabel("GRPO step")
    axes[1, 0].text(98, LAM + 0.05, "starting λ", ha="right", va="bottom", fontsize=7.5, color=INK2)
    axes[0, 0].set_ylabel("Rollouts that hand off (%)\n3-step average")
    axes[1, 0].set_ylabel("λ")
    axes[0, 0].set_ylim(0, 105)
    axes[0, 1].legend(loc="upper right")
    for ax, letter in zip(axes.flat, "abcd"):
        panel(ax, letter)
    save(fig, "fig6_dual_ascent")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ladder()
    difficulty()
    rho = shared_axis()
    handover()
    training()
    dual()
    print(f"wrote {OUT}; Spearman in figure 3: {rho:.3f}")


if __name__ == "__main__":
    main()
