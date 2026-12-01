"""MATH TEST cost vs accuracy, with the same-rate random line."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, ROOT, TABLES, read_jsonl
sys.path.insert(0, str(ROOT / "scripts"))
from plots import INK, INK2, SURFACE, S1, S2, S3, separate, style

PLOTS = ROOT / "plots"
SCORED = ROOT / "results" / "scored"
REF = "#8a887f"
COL = {"runA ckpt100": S1, "runD ckpt25": S3, "R-immediate": INK}


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(TABLES / "test_main.csv")
    g = m[m.dataset == "math"].set_index("system")
    small = read_jsonl(SCORED / "sr-refsmall-math.jsonl")
    big = {r["id"]: r for r in read_jsonl(SCORED / "sr-refbig-math.jsonl")}
    ids = [r["id"] for r in small if r["id"] in big]
    sm = {r["id"]: r for r in small}
    sc = np.array([bool(sm[i]["correct"]) for i in ids], float)
    st = np.array([sm[i]["gen_tokens"] for i in ids], float)
    bc = np.array([bool(big[i]["correct"]) for i in ids], float)
    bt = np.array([big[i]["gen_tokens"] for i in ids], float)
    rates = np.linspace(0, 1, 201)
    rx = [float((st + r * bt * C_BIG_BIG).mean()) for r in rates]
    ry = [100.0 * ((1 - r) * sc + r * bc).mean() for r in rates]

    fig, ax = plt.subplots(figsize=(9.4, 6.3), dpi=200)
    fig.patch.set_facecolor(SURFACE); style(ax)
    ax.plot(rx, ry, color=REF, linewidth=2.0, zorder=4,
            label="same-rate random routing")
    anns, xy = [], []
    for label, dx, ha in (("1.5B alone", -10, "right"), ("7B alone", 12, "left")):
        r = g.loc[label]
        ax.scatter([r.mean_cost], [r.accuracy], s=85, color=REF,
                   edgecolor=SURFACE, linewidths=1.4, zorder=6)
        anns.append(ax.annotate(f"{label}\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
                                (r.mean_cost, r.accuracy),
                                textcoords="offset points", xytext=(dx, 6),
                                fontsize=8, color=INK2, linespacing=1.3, ha=ha))
        xy.append((r.mean_cost, r.accuracy))

    for label, mk, sz in (("R-immediate", "*", 300), ("runA ckpt100", "o", 170),
                          ("runD ckpt25", "o", 170)):
        if label not in g.index:
            continue
        r = g.loc[label]
        ax.scatter([r.mean_cost], [r.accuracy], s=sz, marker=mk,
                   color=COL[label], edgecolor=SURFACE, linewidths=1.5, zorder=8,
                   label=label)
        anns.append(ax.annotate(
            f"{label}\n{r.handoff_rate_pct:.1f}% handoff\n"
            f"{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}",
            (r.mean_cost, r.accuracy), textcoords="offset points",
            xytext=(12, -8), fontsize=7.5, color=INK2, linespacing=1.3))
        xy.append((r.mean_cost, r.accuracy))

    r2 = g[g.index.str.startswith("Router 2")]
    if not r2.empty:
        ax.scatter(r2.mean_cost, r2.accuracy, s=120, marker="D", color=S2,
                   edgecolor=SURFACE, linewidths=1.4, zorder=7,
                   label="Router 2 (DEV-fitted, matched rate)")
        for _, r in r2.iterrows():
            xy.append((r.mean_cost, r.accuracy))

    ax.set_xlabel("mean cost per question   (small tokens x 1  +  7B tokens x 5)",
                  fontsize=9.5, color=INK2)
    ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
    ax.set_title("MATH TEST (4,500) — restart mode, held-out split",
                 fontsize=12.5, color=INK, pad=12, loc="left")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi-lo)*0.12, hi + (hi-lo)*0.14)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi-lo)*0.16, hi + (hi-lo)*0.10)
    leg = ax.legend(frameon=False, fontsize=8.5, ncol=3,
                    bbox_to_anchor=(0.0, -0.20, 1.0, 0.10), loc="upper left",
                    borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.012, 0.012,
             "All handoffs are answered by the 7B from scratch (restart mode). "
             "A system beats routing at random only if it sits ABOVE the grey "
             "line at its own cost.\nBoth RL checkpoints do, by about 1.5 points, "
             "significant after Holm correction across the two pre-registered "
             "comparisons.", fontsize=7.5, color=REF, va="bottom",
             linespacing=1.4)
    fig.tight_layout(rect=(0, 0.155, 1, 1))
    separate(fig, ax, anns, xy)
    out = PLOTS / "test_math.png"
    fig.savefig(out, facecolor=SURFACE); plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
