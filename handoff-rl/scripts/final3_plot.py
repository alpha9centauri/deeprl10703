"""final3 figures: MATH DEV cost vs accuracy (final2 + final3), and KL curves."""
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
RUNCOL = {"A": S1, "B": S2, "C": "#8a887f", "D": S3}


def smooth(y, k=9):
    """Centred moving average over whatever window is available.

    np.convolve(..., mode="same") zero-pads, which drags the ends toward zero
    and reads as a real collapse.
    """
    y = np.asarray(y, float)
    if len(y) < 3:
        return y
    h = k // 2
    return np.array([np.nanmean(y[max(0, i - h):min(len(y), i + h + 1)])
                     for i in range(len(y))])


def fig_cost_acc():
    ds = "math"
    m3 = pd.read_csv(TABLES / "final3_main.csv")
    g = m3[m3.dataset == ds].set_index("system")
    old = None
    if (TABLES / "final2_main.csv").exists():
        o = pd.read_csv(TABLES / "final2_main.csv")
        old = o[(o.dataset == ds) & o["step"].notna()]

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

    fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=200)
    fig.patch.set_facecolor(SURFACE); style(ax)
    ax.plot(rx, ry, color=REF, linewidth=2.0, zorder=4,
            label="same-rate random routing")
    anns, xy = [], []
    for label, dx, ha in (("1.5B alone", -10, "right"), ("7B alone", 12, "left")):
        if label not in g.index:
            continue
        r = g.loc[label]
        ax.scatter([r.mean_cost], [r.accuracy], s=85, color=REF,
                   edgecolor=SURFACE, linewidths=1.4, zorder=6)
        anns.append(ax.annotate(
            f"{label}\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
            (r.mean_cost, r.accuracy), textcoords="offset points",
            xytext=(dx, 6), fontsize=8, color=INK2, linespacing=1.3, ha=ha))
        xy.append((r.mean_cost, r.accuracy))

    if old is not None and not old.empty:
        ax.scatter(old.mean_cost, old.accuracy, s=48, marker="o", color=REF,
                   alpha=0.55, edgecolor=SURFACE, linewidths=1.0, zorder=5,
                   label="final2 checkpoints (lr 2e-5, 12)")
    if "R-immediate" in g.index:
        r = g.loc["R-immediate"]
        ax.scatter([r.mean_cost], [r.accuracy], s=300, marker="*", color=INK,
                   edgecolor=SURFACE, linewidths=1.5, zorder=9,
                   label="R-immediate (start)")
        anns.append(ax.annotate(
            f"R-immediate\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
            (r.mean_cost, r.accuracy), textcoords="offset points",
            xytext=(12, 8), fontsize=8, color=INK, linespacing=1.3))
        xy.append((r.mean_cost, r.accuracy))

    floor = float(g.loc["1.5B alone"].accuracy) if "1.5B alone" in g.index else 0.0
    dropped = []
    for key, col in RUNCOL.items():
        sub = g[g.index.str.startswith(f"{key} (")]
        if sub.empty:
            continue
        dead = sub[sub.accuracy < floor]
        dropped += [f"{i.split(' step')[0].split(' (')[0]}@{i.split('step')[-1]}"
                    f" {r.accuracy:.1f}%" for i, r in dead.iterrows()]
        sub = sub[sub.accuracy >= floor]
        if sub.empty:
            continue
        sub = sub.assign(step=[int(s.split("step")[-1]) for s in sub.index]) \
                 .sort_values("step")
        lbl = sub.index[0].split(" step")[0]
        ax.plot(sub.mean_cost, sub.accuracy, color=col, linewidth=1.6,
                alpha=0.8, zorder=7)
        ax.scatter(sub.mean_cost, sub.accuracy, s=150, marker="o", color=col,
                   edgecolor=SURFACE, linewidths=1.5, zorder=8, label=lbl)
        for _, r in sub.iterrows():
            anns.append(ax.annotate(
                f"{int(r.step)}\n{r.handoff_rate_pct:.1f}% handoff",
                (r.mean_cost, r.accuracy), textcoords="offset points",
                xytext=(10, -6), fontsize=7.5, color=INK2, linespacing=1.3))
            xy.append((r.mean_cost, r.accuracy))

    ax.set_xlabel("mean cost per question   (small tokens x 1  +  7B tokens x 5)",
                  fontsize=9.5, color=INK2)
    ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
    ax.set_title("final3: a 10x learning rate, and the truncation fix — "
                 "MATH (DEV, 1,000)", fontsize=12.5, color=INK, pad=12,
                 loc="left")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi-lo)*0.14, hi + (hi-lo)*0.14)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi-lo)*0.22, hi + (hi-lo)*0.10)
    leg = ax.legend(frameon=False, fontsize=8.5, ncol=3,
                    bbox_to_anchor=(0.0, -0.20, 1.0, 0.10), loc="upper left",
                    borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(INK2)
    cap = ("All handoffs are answered by the 7B from scratch (restart mode). "
           "final2's twelve checkpoints at lr 2e-5 are in grey for contrast.\n"
           "A system beats routing at random only if it sits ABOVE the line at "
           "its own cost; moving along the line is just buying more or less 7B.")
    if dropped:
        cap += ("\nNot plotted, below the 1.5B-alone floor after the policy "
                "diverged at beta=0: " + ", ".join(dropped) + ".")
    fig.text(0.012, 0.012, cap, fontsize=7.5, color=REF, va="bottom",
             linespacing=1.4)
    fig.tight_layout(rect=(0, 0.175, 1, 1))
    separate(fig, ax, anns, xy)
    out = PLOTS / "final3_math.png"
    fig.savefig(out, facecolor=SURFACE); plt.close(fig)
    print(f"wrote {out}")


def fig_curves():
    runs = [(k, RUNS / f"final3-run{k}") for k in ("A", "B", "C", "D")]
    runs = [(k, d) for k, d in runs if (d / "rollout_stats.json").exists()]
    if not runs:
        print("[skip] no rollout stats yet"); return
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 8.6), dpi=200, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for a in axes:
        style(a)
    for k, d in runs:
        st = json.load(open(d / "rollout_stats.json"))["steps"]
        x = np.array([s["step"] for s in st])
        col = RUNCOL[k]
        series = [np.array([100.0 * s["chosen"] / s["n"] for s in st], float),
                  np.array([s["mean_reward"] for s in st], float),
                  np.array([s.get("kl_to_start", np.nan) for s in st], float)]
        for a, y in zip(axes, series):
            a.plot(x, y, color=col, linewidth=0.8, alpha=0.25, zorder=3)
            a.plot(x, smooth(y), color=col, linewidth=2.0, zorder=5,
                   label=f"run {k}")
    axes[0].set_ylabel("model-chosen handoff rate (%)", fontsize=9, color=INK2)
    axes[1].set_ylabel("mean reward", fontsize=9, color=INK2)
    axes[2].set_ylabel("KL to the starting policy (k3)", fontsize=9, color=INK2)
    axes[2].set_yscale("symlog", linthresh=1e-4)
    axes[2].axhline(0.006, color=REF, linewidth=1.4, linestyle=(0, (4, 3)),
                    zorder=4)
    axes[2].annotate("final2 lambda=1.0 per-step KL maximum (0.006)",
                     (0.985, 0.006), xycoords=("axes fraction", "data"),
                     textcoords="offset points", xytext=(0, -12), fontsize=7.5,
                     color=REF, ha="right")
    axes[0].set_title("final3 training curves: lr 2e-4 at lambda=1.0",
                      fontsize=12.5, color=INK, pad=12, loc="left")
    axes[-1].set_xlabel("GRPO step", fontsize=9.5, color=INK2)
    leg = axes[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="best")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.012, 0.012,
             "Thin line: per-step value. Thick line: 9-step moving average. "
             "Run A has beta=0.04, run B beta=0.\nThe KL axis is symlog: "
             "final2 never left the dashed line's order of magnitude in 400 "
             "steps.", fontsize=7.5, color=REF, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = PLOTS / "final3_curves.png"
    fig.savefig(out, facecolor=SURFACE); plt.close(fig)
    print(f"wrote {out}")


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig_curves()
    if (TABLES / "final3_main.csv").exists():
        fig_cost_acc()
    else:
        print("[skip] final3_main.csv missing; run final3_analyze.py first")


if __name__ == "__main__":
    main()
