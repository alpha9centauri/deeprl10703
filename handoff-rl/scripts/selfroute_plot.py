"""Cost-vs-accuracy plot per dataset for the self-routing baseline.

Points: small alone, big alone, the fixed handoff cuts, variants A and B.
Line:   same-rate random routing, swept across routing rates 0..100%.

Router 2 is deliberately absent: its coefficients were cross-fitted on the Week 1
questions, which share nothing with the Week 5 test split, so transferring it
would be meaningless. Refitting it belongs on the dev split.

Palette: slots 1-3 of the data-viz reference categorical palette, validated with
that skill's validator (all-pairs, light: all checks pass; the aqua contrast WARN
is relieved by a direct label on every mark).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selfroute_common import ROOT, SCORED, TABLES, read_jsonl

sys.path.insert(0, str(ROOT / "scripts"))
from plots import INK, INK2, SURFACE, S1, S2, S3, separate, style

C_BIG = 5.0
PLOTS = ROOT / "plots"
NICE = {"gsm8k": "GSM8K  (Week 5 test, 3,473 questions)",
        "math": "MATH  (Week 5 test, 4,500 questions)"}
REF_INK = "#8a887f"


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "sr"
    main_df = pd.read_csv(TABLES / "w5_selfroute_main.csv")
    PLOTS.mkdir(parents=True, exist_ok=True)

    for ds in ("gsm8k", "math"):
        g = main_df[main_df.dataset == ds].set_index("system")
        small = {r["id"]: r for r in read_jsonl(SCORED / f"{tag}-refsmall-{ds}.jsonl")}
        big = {r["id"]: r for r in read_jsonl(SCORED / f"{tag}-refbig-{ds}.jsonl")}
        ids = sorted(set(small) & set(big))
        sc = np.array([small[i]["correct"] for i in ids], float)
        bc = np.array([big[i]["correct"] for i in ids], float)
        st = np.array([small[i]["gen_tokens"] for i in ids], float)
        bt = np.array([big[i]["gen_tokens"] for i in ids], float)

        fig, ax = plt.subplots(figsize=(8.4, 6.2), dpi=200)
        fig.patch.set_facecolor(SURFACE)
        style(ax)
        anns, xy, obstacles = [], [], []

        # same-rate random routing, swept
        rates = np.linspace(0, 1, 101)
        racc = [100.0 * ((1 - r) * sc + r * bc).mean() for r in rates]
        rcost = [float((st + r * bt * C_BIG).mean()) for r in rates]
        ax.plot(rcost, racc, color=S3, linewidth=2.0, zorder=4,
                label="same-rate random routing", solid_capstyle="round")
        obstacles.extend(zip(rcost, racc))

        for label, colour, marker, size in [
                ("small alone", REF_INK, "o", 80), ("big alone", REF_INK, "o", 80),
                ("variant A", S1, "D", 150), ("variant B", S2, "D", 150)]:
            if label not in g.index:
                continue
            row = g.loc[label]
            ax.scatter([row.mean_cost], [row.accuracy], s=size, marker=marker,
                       color=colour, edgecolor=SURFACE, linewidths=1.5, zorder=6,
                       label=label if label.startswith("variant") else None)
            extra = (f"\nhandoff {row.handoff_rate_pct:.1f}%"
                     if not pd.isna(row.handoff_rate_pct) else "")
            anns.append(ax.annotate(
                f"{label}{extra}\n{row.accuracy:.1f}%  ·  cost {row.mean_cost:.0f}",
                (row.mean_cost, row.accuracy), textcoords="offset points",
                xytext=(14, 6), fontsize=7.5, color=INK2, linespacing=1.3))
            xy.append((row.mean_cost, row.accuracy))

        ax.scatter([], [], s=80, marker="o", color=REF_INK, label="reference system")
        ax.set_xlabel("mean cost per question   (small tokens x 1  +  big tokens x 5)",
                      fontsize=9.5, color=INK2)
        ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
        ax.set_title(f"Prompted self-routing — {NICE[ds]}", fontsize=12, color=INK,
                     pad=12, loc="left")
        lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.24)
        # small alone and both variants land almost on top of each other, so their
        # labels need room to stack downward without running into the axis
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi - lo) * 0.38, hi + (hi - lo) * 0.10)
        leg = ax.legend(frameon=False, fontsize=8.5, ncol=3,
                        bbox_to_anchor=(0.0, -0.20, 1.0, 0.10), loc="upper left",
                        borderaxespad=0.0)
        for t in leg.get_texts():
            t.set_color(INK2)
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        fig.text(0.012, 0.015,
                 "A variant is only better than routing at random if it sits ABOVE the "
                 "random line at its own cost.\nRouter 2 is omitted: it was fitted on "
                 "the Week 1 questions, which share nothing with this split.",
                 fontsize=7.5, color=REF_INK, va="bottom", linespacing=1.4)
        separate(fig, ax, anns, xy + obstacles)
        out = PLOTS / f"w5_selfroute_{ds}.png"
        fig.savefig(out, facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
