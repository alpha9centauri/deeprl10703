"""Week 3 plots: does truncated sample agreement buy anything? CPU only.

Reads tables/w3_trunc_agreement_auc.csv (written by trunc_agreement.py) plus the
committed Week 2b reference points.

Two panels per dataset:
  (a) AUC against mean extra-token cost - the deliverable curve, with the
      full-sample agreement points and the FREE log-prob AUC as the two things a
      cheap point would have to beat.
  (b) AUC against the fraction of samples that have finished within N - the
      mechanism, which is what explains panel (a).

Colors are slots 1-3 of the data-viz reference categorical palette, re-validated
before use with that skill's validator:
  slots 1-3, --mode light --pairs all, surface #fcfcfb : ALL CHECKS PASS
  (CVD worst all-pairs dE 9.2 deutan; normal-vision worst dE 24.0; contrast on
   #1baf7a is 2.74:1, flagged "relief required" and relieved here by a direct
   label on every coloured series plus the table view in
   tables/w3_trunc_agreement_auc.csv)
Six definitions exceed the three-slot cap, so the three carrying the argument take
the colour slots and the other three are thin neutral lines with their own direct
labels - identity never rests on colour alone. Light surface only: these are PNGs
for a report, not a theme-aware page.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, TABLES
from plots import GRID, INK, INK2, S1, S2, S3, SURFACE, separate, style

NICE = {"gsm8k": "GSM8K (1319 questions)", "math500": "MATH-500 (500 questions)"}
REF_INK = "#8a887f"
# AUC of the 7 log-prob features, which cost ZERO extra tokens (w2_router2_auc.csv)
LOGPROB = {"gsm8k": 0.8001, "math500": 0.8673}
TARGET = 0.85

# (definition, label, colour, linestyle) - coloured slots first
SERIES = [
    ("prefix_overlap", "prefix overlap", S1, "-"),
    ("last_number", "last number", S2, "-"),
    ("boxed_strict", "boxed (control)", S3, "-"),
    ("last_equals_number", "last number after =", INK2, "--"),
    ("pairwise_self", "pairwise self", INK2, ":"),
    ("pairwise_self_equals", "pairwise self after =", INK2, "-."),
]
K = 4


def xy(d, ds, defn):
    g = d[(d.dataset == ds) & (d.definition == defn) & (d.k == K)].copy()
    g["sort"] = g.mean_extra_tokens
    g = g.sort_values("sort").dropna(subset=["auc_greedy_small_is_right"])
    return g.mean_extra_tokens.tolist(), g.auc_greedy_small_is_right.tolist(), g


def main():
    d = pd.read_csv(TABLES / "w3_trunc_agreement_auc.csv")
    ref = pd.read_csv(TABLES / "w2b_agreement_auc.csv")
    stats = pd.read_csv(TABLES / "w2b_agreement_stats.csv")
    PLOTS.mkdir(parents=True, exist_ok=True)

    for ds in ("gsm8k", "math500"):
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.0), dpi=200)
        fig.patch.set_facecolor(SURFACE)
        for a in (ax, ax2):
            style(a)

        # ---- panel (a): AUC vs cost
        # Only the three colour slots are direct-labelled (the cap is 4); the three
        # neutral series are carried by the legend plus their own line styles.
        anns, pts = [], []
        for defn, label, col, ls in SERIES:
            x, y, _ = xy(d, ds, defn)
            if not x:
                continue
            lw = 2.0 if col != INK2 else 1.3
            ax.plot(x, y, color=col, linestyle=ls, linewidth=lw,
                    marker="o" if col != INK2 else None, markersize=5,
                    label=label, zorder=3 if col != INK2 else 2)
            if col != INK2:
                anns.append(ax.annotate(
                    label, (x[-1], y[-1]), textcoords="offset points",
                    xytext=(8, 0), fontsize=8.5, color=INK, va="center"))
                pts.append((x[-1], y[-1]))

        # w2b_agreement_auc.csv carries k inside its `score` string ("agreement k=2")
        rr = ref[ref.dataset == ds].copy()
        rr["k"] = rr.score.str.extract(r"k=(\d)").astype(int)
        r = rr.merge(stats[stats.dataset == ds], on=["dataset", "k"])
        ax.scatter(r.mean_sample_tokens, r.auc_greedy_small_is_right, s=200,
                   marker="*", color=REF_INK, zorder=4,
                   label="full samples (Week 2b)")
        for _, p in r.iterrows():
            anns.append(ax.annotate(
                f"k={int(p.k)} full",
                (p.mean_sample_tokens, p.auc_greedy_small_is_right),
                textcoords="offset points", xytext=(8, -12), fontsize=8.5,
                color=INK2))
            pts.append((p.mean_sample_tokens, p.auc_greedy_small_is_right))

        ax.axhline(LOGPROB[ds], color=INK, linestyle=(0, (6, 4)), linewidth=1.4,
                   zorder=1)
        ax.annotate(f"log-prob features, 0 extra tokens ({LOGPROB[ds]:.4f})",
                    (0.985, LOGPROB[ds]), xycoords=("axes fraction", "data"),
                    xytext=(0, 5), textcoords="offset points", ha="right",
                    fontsize=8.5, color=INK)
        ax.axhline(TARGET, color=REF_INK, linestyle=(0, (2, 3)), linewidth=1.2,
                   zorder=1)
        ax.annotate(f"target AUC {TARGET}", (0.985, TARGET),
                    xycoords=("axes fraction", "data"), xytext=(0, -13),
                    textcoords="offset points", ha="right", fontsize=8.5,
                    color=REF_INK)

        ax.set_xlabel("mean extra tokens charged per question", color=INK2)
        ax.set_ylabel('AUC for "the greedy small answer is right"', color=INK2)
        ax.set_title("(a) what the extra tokens buy", color=INK, fontsize=11,
                     loc="left")
        ax.set_ylim(0.45, 0.98)
        # Headroom on the right so the direct labels sit inside the axes.
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 + 0.30 * (x1 - x0))
        separate(fig, ax, anns, pts)

        # ---- panel (b): the mechanism
        fin = d[(d.dataset == ds) & (d.definition == "length_only") &
                (d.k == K)][["n_tokens", "mean_score"]]
        bx = d[(d.dataset == ds) & (d.definition == "boxed_strict") &
               (d.k == K)][["n_tokens", "auc_greedy_small_is_right"]]
        m = fin.merge(bx, on="n_tokens").dropna()
        ax2.plot(m.mean_score, m.auc_greedy_small_is_right, color=S1,
                 linewidth=2.0, marker="o", markersize=6, zorder=3)
        for _, p in m.iterrows():
            ax2.annotate(f"N={p.n_tokens}", (p.mean_score,
                                             p.auc_greedy_small_is_right),
                         textcoords="offset points", xytext=(7, -4),
                         fontsize=8.5, color=INK2)
        ax2.axhline(0.5, color=GRID, linewidth=1.2, zorder=1)
        ax2.annotate("chance", (0.98, 0.5), xycoords=("axes fraction", "data"),
                     xytext=(0, 5), textcoords="offset points", fontsize=8.5,
                     color=INK2, ha="right")
        ax2.set_xlabel("fraction of the k samples that finished within N",
                       color=INK2)
        ax2.set_ylabel("AUC, boxed agreement on the truncation", color=INK2)
        ax2.set_title("(b) the signal arrives only as samples finish", color=INK,
                      fontsize=11, loc="left")
        ax2.set_ylim(0.45, 0.98)

        fig.suptitle(f"Truncated sample agreement - {NICE[ds]}, k={K}",
                     color=INK, fontsize=13, x=0.012, ha="left")
        # Legend below the figure, so it never sits on top of the curves.
        h, lb = ax.get_legend_handles_labels()
        fig.legend(h, lb, frameon=False, fontsize=8.5, ncols=7,
                   loc="lower center", bbox_to_anchor=(0.5, -0.005))
        fig.tight_layout(rect=(0, 0.065, 1, 0.95))
        out = PLOTS / f"w3_trunc_auc_vs_cost_{ds}.png"
        fig.savefig(out, facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
