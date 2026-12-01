"""MATH DEV cost vs accuracy for the final-phase warm-ups, restart mode."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, ROOT, RUNS, TABLES, read_jsonl
sys.path.insert(0, str(ROOT / "scripts"))
from plots import INK, INK2, SURFACE, S1, S2, S3, separate, style

PLOTS = ROOT / "plots"
REF = "#8a887f"
SHOW = [("e2-restart", REF, "D", 130), ("r-immediate", S1, "*", 300),
        ("r-early", S2, "*", 300)]


def main():
    ds = "math"
    m = pd.read_csv(TABLES / "final1_main.csv")
    g = m[m.dataset == ds].set_index("system")
    base = {r["id"]: r for r in read_jsonl(RUNS / f"eval_base_{ds}.jsonl")}
    big = {r["id"]: r for r in read_jsonl(RUNS / f"devref_big_{ds}_1000.jsonl")}
    ids = sorted(set(base) & set(big))
    sc = np.array([base[i]["correct"] for i in ids], float)
    st = np.array([base[i]["small_tokens"] for i in ids], float)
    bc = np.array([big[i]["correct"] for i in ids], float)
    bt = np.array([big[i]["big_tokens"] for i in ids], float)

    fig, ax = plt.subplots(figsize=(8.4, 6.2), dpi=200)
    fig.patch.set_facecolor(SURFACE); style(ax)
    anns, xy, obs = [], [], []
    rates = np.linspace(0, 1, 101)
    rx = [float((st + r * bt * C_BIG_BIG).mean()) for r in rates]
    ry = [100.0 * ((1 - r) * sc + r * bc).mean() for r in rates]
    ax.plot(rx, ry, color=REF, linewidth=2.0, zorder=4,
            label="same-rate random routing")
    obs.extend(zip(rx, ry))
    for label in ("1.5B alone", "7B alone"):
        r = g.loc[label]
        ax.scatter([r.mean_cost], [r.accuracy], s=80, color=REF, edgecolor=SURFACE,
                   linewidths=1.4, zorder=6)
        anns.append(ax.annotate(f"{label}\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
                                (r.mean_cost, r.accuracy), textcoords="offset points",
                                xytext=(13, 7), fontsize=7.5, color=INK2,
                                linespacing=1.3))
        xy.append((r.mean_cost, r.accuracy))
    for name, colour, mk, sz in SHOW:
        if name not in g.index:
            continue
        r = g.loc[name]
        ax.scatter([r.mean_cost], [r.accuracy], s=sz, marker=mk, color=colour,
                   edgecolor=SURFACE, linewidths=1.5, zorder=7, label=name)
        anns.append(ax.annotate(
            f"{name}\nhandoff {r.handoff_rate_pct:.1f}%\n"
            f"{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
            (r.mean_cost, r.accuracy), textcoords="offset points",
            xytext=(13, -26), fontsize=7.5, color=INK2, linespacing=1.3))
        xy.append((r.mean_cost, r.accuracy))
    ax.set_xlabel("mean cost per question   (small tokens x 1  +  7B tokens x 5)",
                  fontsize=9.5, color=INK2)
    ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
    ax.set_title("Rescue-aware warm-ups, restart mode — MATH (DEV, 1,000)",
                 fontsize=12, color=INK, pad=12, loc="left")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi-lo)*0.08, hi + (hi-lo)*0.24)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi-lo)*0.30, hi + (hi-lo)*0.10)
    leg = ax.legend(frameon=False, fontsize=8.5, ncol=3,
                    bbox_to_anchor=(0.0, -0.20, 1.0, 0.10), loc="upper left",
                    borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.text(0.012, 0.015,
             "All handoffs are answered by the 7B from scratch (restart mode).\n"
             "A system beats routing at random only if it sits ABOVE the grey line "
             "at its own cost.", fontsize=7.5, color=REF, va="bottom",
             linespacing=1.4)
    separate(fig, ax, anns, xy + obs)
    out = PLOTS / "final1_math.png"
    fig.savefig(out, facecolor=SURFACE); plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
