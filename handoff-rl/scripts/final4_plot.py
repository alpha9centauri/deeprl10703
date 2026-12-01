"""final4 figures: MATH TEST cost vs accuracy, and the three training curves."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, ROOT, RUNS, TABLES, read_jsonl
sys.path.insert(0, str(ROOT / "scripts"))
from plots import INK, INK2, SURFACE, S1, S2, S3, separate, style

PLOTS = ROOT / "plots"
SCORED = ROOT / "results" / "scored"
REF = "#8a887f"
LAMCOL = {"0.1": S1, "0.3": S2, "1.0": S3}


def smooth(y, k=9):
    y = np.asarray(y, float)
    if len(y) < 3:
        return y
    h = k // 2
    return np.array([np.nanmean(y[max(0, i-h):min(len(y), i+h+1)]) for i in range(len(y))])


def fig_test():
    m = pd.read_csv(TABLES / "final4_test_main.csv")
    g = m[m.dataset == "math"].set_index("system")
    sm = {r["id"]: r for r in read_jsonl(SCORED / "sr-refsmall-math.jsonl")}
    bg = {r["id"]: r for r in read_jsonl(SCORED / "sr-refbig-math.jsonl")}
    ids = [i for i in sm if i in bg]
    sc = np.array([bool(sm[i]["correct"]) for i in ids], float)
    st = np.array([sm[i]["gen_tokens"] for i in ids], float)
    bc = np.array([bool(bg[i]["correct"]) for i in ids], float)
    bt = np.array([bg[i]["gen_tokens"] for i in ids], float)
    rr = np.linspace(0, 1, 201)
    rx = [float((st + r * bt * C_BIG_BIG).mean()) for r in rr]
    ry = [100.0 * ((1 - r) * sc + r * bc).mean() for r in rr]

    fig, ax = plt.subplots(figsize=(9.6, 6.3), dpi=200)
    fig.patch.set_facecolor(SURFACE); style(ax)
    ax.plot(rx, ry, color=REF, linewidth=2.0, zorder=4, label="same-rate random routing")
    anns, xy = [], []
    for label, dx, ha in (("1.5B alone", -10, "right"), ("7B alone", 12, "left")):
        r = g.loc[label]
        ax.scatter([r.mean_cost], [r.accuracy], s=85, color=REF, edgecolor=SURFACE,
                   linewidths=1.4, zorder=6)
        anns.append(ax.annotate(f"{label}\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
                    (r.mean_cost, r.accuracy), textcoords="offset points",
                    xytext=(dx, 6), fontsize=8, color=INK2, linespacing=1.3, ha=ha))
        xy.append((r.mean_cost, r.accuracy))
    for label, mk, col, sz in (("R-immediate", "*", INK, 280),
                               ("final3 runA ckpt100", "D", REF, 110)):
        if label not in g.index:
            continue
        r = g.loc[label]
        ax.scatter([r.mean_cost], [r.accuracy], s=sz, marker=mk, color=col,
                   edgecolor=SURFACE, linewidths=1.4, zorder=7, label=label)
        anns.append(ax.annotate(f"{label}\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
                    (r.mean_cost, r.accuracy), textcoords="offset points",
                    xytext=(11, -18), fontsize=7.5, color=INK2, linespacing=1.3))
        xy.append((r.mean_cost, r.accuracy))
    for s in g.index:
        if not s.startswith("lam "):
            continue
        lam = s.split()[1]
        r = g.loc[s]
        ax.scatter([r.mean_cost], [r.accuracy], s=180, marker="o",
                   color=LAMCOL.get(lam, S3), edgecolor=SURFACE, linewidths=1.5,
                   zorder=9, label=f"final4 lambda={lam}")
        anns.append(ax.annotate(
            f"lambda={lam}\n{r.handoff_rate_pct:.1f}% handoff\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
            (r.mean_cost, r.accuracy), textcoords="offset points", xytext=(12, 6),
            fontsize=7.5, color=INK2, linespacing=1.3))
        xy.append((r.mean_cost, r.accuracy))
    ax.set_xlabel("mean cost per question   (small tokens x 1  +  7B tokens x 5)",
                  fontsize=9.5, color=INK2)
    ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
    ax.set_title("final4 lambda sweep on MATH TEST (4,500), clean reward",
                 fontsize=12.5, color=INK, pad=12, loc="left")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi-lo)*0.12, hi + (hi-lo)*0.16)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi-lo)*0.18, hi + (hi-lo)*0.10)
    leg = ax.legend(frameon=False, fontsize=8.5, ncol=3,
                    bbox_to_anchor=(0.0, -0.20, 1.0, 0.10), loc="upper left",
                    borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.012, 0.012,
             "Selected checkpoint per lambda (highest MATH DEV accuracy minus its own random line). "
             "A system beats random only ABOVE the grey line at its own cost.\n"
             "lambda=0.1 and 1.0 do, Holm-corrected; lambda=0.3 does not — and the "
             "ordering is not monotone in lambda.", fontsize=7.5, color=REF,
             va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.155, 1, 1))
    separate(fig, ax, anns, xy)
    fig.savefig(PLOTS / "final4_test_math.png", facecolor=SURFACE); plt.close(fig)
    print(f"wrote {PLOTS/'final4_test_math.png'}")


def fig_curves():
    fig, axes = plt.subplots(4, 1, figsize=(8.8, 10.2), dpi=200, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for a in axes:
        style(a)
    for lam in ("0.1", "0.3", "1.0"):
        f = RUNS / f"final4-lam{lam}" / "rollout_stats.json"
        if not f.exists():
            continue
        d = json.load(open(f))["steps"]
        x = np.array([s["step"] for s in d])
        col = LAMCOL[lam]
        series = [np.array([100.0 * s["chosen"] / s["n"] for s in d], float),
                  np.array([s["mean_reward"] for s in d], float),
                  np.array([100.0 * s.get("clip_rate_self", np.nan) for s in d], float),
                  np.array([s.get("kl_to_start", np.nan) for s in d], float)]
        for a, y in zip(axes, series):
            a.plot(x, y, color=col, linewidth=0.8, alpha=0.25, zorder=3)
            a.plot(x, smooth(y), color=col, linewidth=2.0, zorder=5, label=f"lambda={lam}")
    axes[0].set_ylabel("model-chosen handoff rate (%)", fontsize=9, color=INK2)
    axes[1].set_ylabel("mean reward", fontsize=9, color=INK2)
    axes[2].set_ylabel("self-answer clip rate (%)", fontsize=9, color=INK2)
    axes[2].axhline(20, color=REF, linewidth=1.3, linestyle=(0, (4, 3)), zorder=4)
    axes[2].annotate("20% contamination threshold", (0.985, 20),
                     xycoords=("axes fraction", "data"), textcoords="offset points",
                     xytext=(0, -12), fontsize=7.5, color=REF, ha="right")
    axes[3].set_ylabel("KL to the starting policy (k3)", fontsize=9, color=INK2)
    axes[3].set_yscale("symlog", linthresh=1e-4)
    axes[0].set_title("final4 training curves, all three lambdas",
                      fontsize=12.5, color=INK, pad=12, loc="left")
    axes[-1].set_xlabel("GRPO step", fontsize=9.5, color=INK2)
    leg = axes[0].legend(frameon=False, fontsize=8.5, ncol=3, loc="best")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.012, 0.012,
             "Thin: per step. Thick: 9-step moving average. The clip panel is the "
             "point of this phase — all three runs sit near 1-2%, far below the\n"
             "threshold, so the reward is uncorrupted; and a 10x change in lambda "
             "leaves the handoff rate essentially unchanged.",
             fontsize=7.5, color=REF, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(PLOTS / "final4_curves.png", facecolor=SURFACE); plt.close(fig)
    print(f"wrote {PLOTS/'final4_curves.png'}")


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig_curves(); fig_test()
