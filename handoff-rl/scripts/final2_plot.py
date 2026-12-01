"""final2 figures: MATH DEV cost vs accuracy, and the lambda training curves."""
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
REF = "#8a887f"
# One hue per lambda, assigned in fixed order and never cycled; the step number
# is printed next to every marker, so identity is never colour-alone.
LAMCOL = {0.1: S1, 0.3: S2, 1.0: S3}


def smooth(y, k=9):
    """Centred moving average over whatever window is available.

    np.convolve(..., mode="same") zero-pads, which drags the first and last
    points toward zero and reads as a real collapse.
    """
    y = np.asarray(y, float)
    if len(y) < 3:
        return y
    h = k // 2
    return np.array([y[max(0, i - h):min(len(y), i + h + 1)].mean()
                     for i in range(len(y))])


def fig_cost_acc():
    """Full range plus a zoom, because the result IS that everything clusters.

    On the full axis all twelve checkpoints land inside a blob a few tens of
    cost units wide, so per-point step labels there just cascade into a column
    and collide with the axes. The left panel shows where the systems sit
    between the two baselines; the right panel zooms into the blob, which is
    the only place the checkpoints are distinguishable from each other.
    """
    ds = "math"
    m = pd.read_csv(TABLES / "final2_main.csv")
    g = m[m.dataset == ds]
    gi = g.set_index("system")
    base = {r["id"]: r for r in read_jsonl(RUNS / f"eval_base_{ds}.jsonl")}
    big = {r["id"]: r for r in read_jsonl(RUNS / f"devref_big_{ds}_1000.jsonl")}
    ids = sorted(set(base) & set(big))
    sc = np.array([base[i]["correct"] for i in ids], float)
    st = np.array([base[i]["small_tokens"] for i in ids], float)
    bc = np.array([big[i]["correct"] for i in ids], float)
    bt = np.array([big[i]["big_tokens"] for i in ids], float)
    rates = np.linspace(0, 1, 201)
    rx = np.array([float((st + r * bt * C_BIG_BIG).mean()) for r in rates])
    ry = np.array([100.0 * ((1 - r) * sc + r * bc).mean() for r in rates])
    ck = g[g["step"].notna()].copy()
    R = gi.loc["R-immediate"] if "R-immediate" in gi.index else None

    fig, (ax, az) = plt.subplots(1, 2, figsize=(12.6, 6.0), dpi=200,
                                 gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor(SURFACE)
    for a in (ax, az):
        a.set_facecolor(SURFACE); style(a)
        a.plot(rx, ry, color=REF, linewidth=2.0, zorder=4,
               label="same-rate random routing")

    # ---- left: full range ----
    anns, xy = [], []
    # 1.5B is labelled to its LEFT: the zoom rectangle sits immediately to its
    # upper right and a right-hand label runs underneath the box.
    for label, dx, ha in (("1.5B alone", -10, "right"), ("7B alone", 12, "left")):
        r = gi.loc[label]
        ax.scatter([r.mean_cost], [r.accuracy], s=85, color=REF,
                   edgecolor=SURFACE, linewidths=1.4, zorder=6)
        anns.append(ax.annotate(
            f"{label}\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
            (r.mean_cost, r.accuracy), textcoords="offset points",
            xytext=(dx, 6), fontsize=8, color=INK2, linespacing=1.3,
            ha=ha))
        xy.append((r.mean_cost, r.accuracy))
    for lam, sub in ck.groupby("lambda"):
        ax.scatter(sub.mean_cost, sub.accuracy, s=55, marker="o",
                   color=LAMCOL.get(float(lam), S3), edgecolor=SURFACE,
                   linewidths=1.2, zorder=7, label=f"GRPO lambda={lam}")
    if R is not None:
        ax.scatter([R.mean_cost], [R.accuracy], s=240, marker="*", color=INK,
                   edgecolor=SURFACE, linewidths=1.4, zorder=8,
                   label="R-immediate (GRPO start)")

    # zoom rectangle on the left panel, drawn around the cluster
    pad_x = max(60.0, 0.12 * (ck.mean_cost.max() - ck.mean_cost.min()))
    pad_y = max(1.0, 0.25 * (ck.accuracy.max() - ck.accuracy.min()))
    xs = [ck.mean_cost.min() - pad_x, ck.mean_cost.max() + pad_x]
    ys = [ck.accuracy.min() - pad_y, ck.accuracy.max() + pad_y]
    if R is not None:
        xs = [min(xs[0], R.mean_cost - 25), max(xs[1], R.mean_cost + 25)]
        ys = [min(ys[0], R.accuracy - 0.4), max(ys[1], R.accuracy + 0.4)]
    ax.add_patch(plt.Rectangle((xs[0], ys[0]), xs[1]-xs[0], ys[1]-ys[0],
                               fill=False, edgecolor=INK2, linewidth=1.0,
                               linestyle=(0, (4, 3)), zorder=9))
    ax.annotate("zoom →", (xs[1], ys[1]), textcoords="offset points",
                xytext=(4, 4), fontsize=8, color=INK2)
    ax.set_xlabel("mean cost per question   (small x 1  +  7B x 5)",
                  fontsize=9.5, color=INK2)
    ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
    ax.set_title("Full range", fontsize=10, color=INK2, loc="left")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi-lo)*0.16, hi + (hi-lo)*0.12)

    # ---- right: the cluster ----
    zanns, zxy = [], []
    for lam, sub in ck.groupby("lambda"):
        sub = sub.sort_values("step")
        col = LAMCOL.get(float(lam), S3)
        az.plot(sub.mean_cost, sub.accuracy, color=col, linewidth=1.3,
                alpha=0.6, zorder=6)
        az.scatter(sub.mean_cost, sub.accuracy, s=130, marker="o", color=col,
                   edgecolor=SURFACE, linewidths=1.5, zorder=7)
        for _, r in sub.iterrows():
            zanns.append(az.annotate(f"{int(r.step)}", (r.mean_cost, r.accuracy),
                                     textcoords="offset points", xytext=(8, 5),
                                     fontsize=7.5, color=INK2))
            zxy.append((r.mean_cost, r.accuracy))
    if R is not None:
        az.scatter([R.mean_cost], [R.accuracy], s=320, marker="*", color=INK,
                   edgecolor=SURFACE, linewidths=1.5, zorder=8)
        zanns.append(az.annotate(
            f"R-immediate\n{R.accuracy:.1f}%  ·  {R.mean_cost:.0f}",
            (R.mean_cost, R.accuracy), textcoords="offset points",
            xytext=(-12, 10), fontsize=8, color=INK, linespacing=1.3,
            ha="right"))
        zxy.append((R.mean_cost, R.accuracy))
    az.set_xlim(*xs); az.set_ylim(*ys)
    az.set_xlabel("mean cost per question", fontsize=9.5, color=INK2)
    az.set_title("Zoom on the checkpoints (numbers are GRPO steps)",
                 fontsize=10, color=INK2, loc="left")

    fig.suptitle("GRPO in restart mode, lambda sweep — MATH (DEV, 1,000)",
                 fontsize=13, color=INK, x=0.012, ha="left", y=0.975)
    h, l = ax.get_legend_handles_labels()
    leg = fig.legend(h, l, frameon=False, fontsize=8.5, ncol=5,
                     loc="lower center", bbox_to_anchor=(0.5, 0.055))
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.012, 0.012,
             "All handoffs are answered by the 7B from scratch (restart mode). "
             "A checkpoint beats routing at random only if it sits ABOVE the "
             "grey line at its own cost.\nEvery checkpoint of every lambda "
             "lands on the line, inside a blob roughly 90 cost units wide — "
             "which is the result.",
             fontsize=7.5, color=REF, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.125, 1, 0.955))
    separate(fig, ax, anns, xy)
    separate(fig, az, zanns, zxy)
    out = PLOTS / "final2_math.png"
    fig.savefig(out, facecolor=SURFACE); plt.close(fig)
    print(f"wrote {out}")


def fig_curves(runs):
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 8.4), dpi=200, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    panels = [("mean reward", "mean_reward", 1.0),
              ("model-chosen handoff rate (%)", "chosen", 100.0),
              ("forced-exploration share (%)", "forced", 100.0)]
    for ax in axes:
        style(ax)
    for lam, run in runs:
        f = RUNS / run / "rollout_stats.json"
        if not f.exists():
            print(f"[skip] {f} missing"); continue
        d = json.load(open(f))["steps"]
        x = np.array([r["step"] for r in d])
        col = LAMCOL.get(float(lam), S3)
        for ax, (lbl, key, scale) in zip(axes, panels):
            if key == "mean_reward":
                y = np.array([r[key] for r in d], float)
            else:
                y = np.array([r[key] / r["n"] for r in d], float)
            y = y * scale
            ax.plot(x, y, color=col, linewidth=0.8, alpha=0.25, zorder=3)
            ax.plot(x, smooth(y), color=col, linewidth=2.0, zorder=5,
                    label=f"lambda={lam}")
            ax.set_ylabel(lbl, fontsize=9, color=INK2)
    axes[0].set_title("GRPO restart mode: training curves by lambda",
                      fontsize=12, color=INK, pad=12, loc="left")
    axes[-1].set_xlabel("GRPO step", fontsize=9.5, color=INK2)
    leg = axes[0].legend(frameon=False, fontsize=8.5, ncol=3, loc="best")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.012, 0.012,
             "Thin line: per-step value. Thick line: 9-step moving average. "
             "Reward is not comparable across lambdas by construction —\n"
             "a larger lambda subtracts more cost — so read the levels within a "
             "lambda and the shapes across them.",
             fontsize=7.5, color=REF, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    out = PLOTS / "final2_curves.png"
    fig.savefig(out, facecolor=SURFACE); plt.close(fig)
    print(f"wrote {out}")


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    runs = [(lam, f"final2-lam{lam}") for lam in (0.1, 0.3, 1.0)
            if (RUNS / f"final2-lam{lam}" / "rollout_stats.json").exists()]
    fig_curves(runs)
    if (TABLES / "final2_main.csv").exists():
        fig_cost_acc()
    else:
        print("[skip] final2_main.csv missing; run final2_analyze.py first")


if __name__ == "__main__":
    main()
