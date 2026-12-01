"""The four report figures, to spec, under fixed filenames. CPU only."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, ROOT, RUNS, TABLES, read_jsonl
sys.path.insert(0, str(ROOT / "scripts"))
from plots import INK, INK2, SURFACE, S1, S2, S3, separate, style

OUT = Path.home() / "outbox" / "2026-11-26_report-figs"
SCORED = ROOT / "results" / "scored"
REF = "#8a887f"


def smooth(y, k=9):
    y = np.asarray(y, float)
    if len(y) < 3:
        return y
    h = k // 2
    return np.array([np.nanmean(y[max(0, i-h):min(len(y), i+h+1)]) for i in range(len(y))])


def curves(runs, cols, title, fname, caption, nmax=None):
    """3 panels: handoff rate, mean reward, KL to start (symlog)."""
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 8.6), dpi=200, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for a in axes:
        style(a)
    for label, run in runs:
        f = RUNS / run / "rollout_stats.json"
        if not f.exists():
            print(f"  [skip] {run}")
            continue
        d = json.load(open(f))["steps"]
        x = np.array([s["step"] for s in d])
        c = cols[label]
        for a, y in zip(axes, [
                np.array([100.0*s["chosen"]/s["n"] for s in d], float),
                np.array([s["mean_reward"] for s in d], float),
                np.array([s.get("kl_to_start", np.nan) for s in d], float)]):
            a.plot(x, y, color=c, linewidth=0.8, alpha=0.25, zorder=3)
            a.plot(x, smooth(y), color=c, linewidth=2.0, zorder=5, label=label)
    axes[0].set_ylabel("model-chosen handoff rate (%)", fontsize=9, color=INK2)
    axes[1].set_ylabel("mean reward", fontsize=9, color=INK2)
    axes[2].set_ylabel("KL to the starting policy (k3)", fontsize=9, color=INK2)
    axes[2].set_yscale("symlog", linthresh=1e-4)
    axes[0].set_title(title, fontsize=12.5, color=INK, pad=12, loc="left")
    axes[-1].set_xlabel("GRPO step", fontsize=9.5, color=INK2)
    if nmax:
        axes[0].set_xlim(-1, nmax)
    leg = axes[0].legend(frameon=False, fontsize=8.5, ncol=4, loc="best")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.012, 0.012, caption, fontsize=7.5, color=REF, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / fname, facecolor=SURFACE); plt.close(fig)
    print(f"  wrote {fname}")


def math_test():
    """MATH TEST cost vs accuracy: baselines, random line, R-immediate,
    both final3 checkpoints, the three final4 selected, Router 2 at runA's rate."""
    t = pd.read_csv(TABLES / "test_main.csv"); t = t[t.dataset == "math"].set_index("system")
    f4 = pd.read_csv(TABLES / "final4_test_main.csv"); f4 = f4[f4.dataset == "math"].set_index("system")
    sm = {r["id"]: r for r in read_jsonl(SCORED / "sr-refsmall-math.jsonl")}
    bg = {r["id"]: r for r in read_jsonl(SCORED / "sr-refbig-math.jsonl")}
    ids = [i for i in sm if i in bg]
    sc = np.array([bool(sm[i]["correct"]) for i in ids], float)
    st = np.array([sm[i]["gen_tokens"] for i in ids], float)
    bc = np.array([bool(bg[i]["correct"]) for i in ids], float)
    bt = np.array([bg[i]["gen_tokens"] for i in ids], float)
    rr = np.linspace(0, 1, 201)
    rx = [float((st + r*bt*C_BIG_BIG).mean()) for r in rr]
    ry = [100.0*((1-r)*sc + r*bc).mean() for r in rr]

    fig, ax = plt.subplots(figsize=(10.0, 6.6), dpi=200)
    fig.patch.set_facecolor(SURFACE); style(ax)
    ax.plot(rx, ry, color=REF, linewidth=2.0, zorder=4, label="same-rate random routing")
    anns, xy = [], []

    def pt(x_, y_, lab, col, mk, sz, note, dx=12, dy=6, ha="left"):
        ax.scatter([x_], [y_], s=sz, marker=mk, color=col, edgecolor=SURFACE,
                   linewidths=1.4, zorder=8, label=lab)
        anns.append(ax.annotate(note, (x_, y_), textcoords="offset points",
                                xytext=(dx, dy), fontsize=7.5, color=INK2,
                                linespacing=1.3, ha=ha))
        xy.append((x_, y_))

    for lab, dx, ha in (("1.5B alone", -10, "right"), ("7B alone", 12, "left")):
        r = t.loc[lab]
        pt(r.mean_cost, r.accuracy, None, REF, "o", 85,
           f"{lab}\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}", dx, 6, ha)
    r = t.loc["R-immediate"]
    pt(r.mean_cost, r.accuracy, "R-immediate (warm-up)", INK, "*", 300,
       f"R-immediate\n{r.handoff_rate_pct:.1f}% handoff\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}", 12, -30)
    for lab, name in (("final3 runA ckpt100", "runA ckpt100"),
                      ("final3 runD ckpt25", "runD ckpt25")):
        r = t.loc[name]
        pt(r.mean_cost, r.accuracy, lab, S2, "D", 120,
           f"{lab.replace('final3 ','')}\n{r.handoff_rate_pct:.1f}%  ·  {r.accuracy:.1f}%", 11, -22)
    for s in f4.index:
        if not s.startswith("lam "):
            continue
        lam = s.split()[1]; r = f4.loc[s]
        pt(r.mean_cost, r.accuracy, f"final4 lambda={lam}",
           {"0.1": S1, "0.3": "#b05ad6", "1.0": S3}[lam], "o", 170,
           f"lambda={lam}\n{r.handoff_rate_pct:.1f}% handoff\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}")
    r = t.loc["Router 2 @29.4%"]
    pt(r.mean_cost, r.accuracy, "Router 2 @ runA's rate (29.4%)", "#1b9e77", "P", 170,
       f"Router 2 @29.4%\n{r.accuracy:.1f}%  ·  {r.mean_cost:.0f}", 12, 8)

    ax.set_xlabel("mean cost per question   (small tokens x 1  +  7B tokens x 5)",
                  fontsize=9.5, color=INK2)
    ax.set_ylabel("accuracy (%)", fontsize=9.5, color=INK2)
    ax.set_title("MATH TEST (4,500) — restart mode, held-out split",
                 fontsize=12.5, color=INK, pad=12, loc="left")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo-(hi-lo)*0.13, hi+(hi-lo)*0.16)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo-(hi-lo)*0.20, hi+(hi-lo)*0.10)
    leg = ax.legend(frameon=False, fontsize=8.5, ncol=3,
                    bbox_to_anchor=(0.0, -0.20, 1.0, 0.10), loc="upper left",
                    borderaxespad=0.0)
    for tx in leg.get_texts():
        tx.set_color(INK2)
    fig.text(0.012, 0.012,
             "All handoffs answered by the 7B from scratch. A system beats random routing only ABOVE "
             "the grey line at its own cost.\nRouter 2 is fitted on DEV and shown at runA's handoff "
             "rate; it sits higher but also further right, i.e. it spends more.",
             fontsize=7.5, color=REF, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.155, 1, 1))
    separate(fig, ax, anns, xy)
    fig.savefig(OUT / "final4_math_test.png", facecolor=SURFACE); plt.close(fig)
    print("  wrote final4_math_test.png")


def final5_vs_final4():
    """Handoff rate only: final5 grpo beside final4 dapo, lambda 0.1 and 1.0."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=200, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for col, (phase, lt, nmax) in enumerate((("final4", "dapo", 100), ("final5", "grpo", 50))):
        a = axes[col]; style(a)
        for lam, c in (("0.1", S1), ("1.0", S3)):
            f = RUNS / f"{phase}-lam{lam}" / "rollout_stats.json"
            if not f.exists():
                continue
            d = json.load(open(f))["steps"]
            x = np.array([s["step"] for s in d])
            y = np.array([100.0*s["chosen"]/s["n"] for s in d], float)
            a.plot(x, y, color=c, linewidth=0.8, alpha=0.25, zorder=3)
            a.plot(x, smooth(y, 5), color=c, linewidth=2.2, zorder=5, label=f"lambda={lam}")
        a.set_xlim(-1, nmax); a.set_xlabel("GRPO step", fontsize=9.5, color=INK2)
        a.set_title(f"{phase}: loss_type='{lt}'", fontsize=11.5, color=INK, loc="left", pad=10)
    axes[0].set_ylabel("model-chosen handoff rate (%)", fontsize=9.5, color=INK2)
    leg = axes[0].legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.010, 0.015,
             "Under 'dapo' the handoff decision carries ~0.25% of the batch gradient; under 'grpo', ~23%. "
             "Giving it that weight did not make lambda steer the rate —\nit made the decision unstable: "
             "lambda=0.1 extinguished the action by step 4 and never recovered. final5 lambda=1.0 was "
             "killed at step 29.",
             fontsize=7.5, color=REF, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(OUT / "final5_curves.png", facecolor=SURFACE); plt.close(fig)
    print("  wrote final5_curves.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curves([("A (lr 2e-4, b 0.04, cap 512)", "final3-runA"),
            ("B (lr 2e-4, b 0, cap 512)", "final3-runB"),
            ("C (lam 0.3, b 0, cap 2048)", "final3-runC"),
            ("D (lam 0.3, b 0.04, cap 2048)", "final3-runD")],
           {"A (lr 2e-4, b 0.04, cap 512)": S1, "B (lr 2e-4, b 0, cap 512)": S2,
            "C (lam 0.3, b 0, cap 2048)": "#8a887f", "D (lam 0.3, b 0.04, cap 2048)": S3},
           "final3 training curves: runs A-D",
           "final3_curves.png",
           "Thin: per step. Thick: 9-step moving average. KL axis is symlog. Runs B and C "
           "have beta=0 and both diverged to a one-token policy (KL ~27);\nA and D have "
           "beta=0.04 and stayed near the start point (KL ~0.002).")
    curves([("lambda=0.1", "final4-lam0.1"), ("lambda=0.3", "final4-lam0.3"),
            ("lambda=1.0", "final4-lam1.0")],
           {"lambda=0.1": S1, "lambda=0.3": "#b05ad6", "lambda=1.0": S3},
           "final4 training curves: the clean lambda sweep (loss_type='dapo')",
           "final4_curves.png",
           "Thin: per step. Thick: 9-step moving average. KL axis is symlog. A 10x change in "
           "lambda separates the reward clearly\nbut leaves the handoff rate essentially "
           "unchanged — all three end between 23% and 26%.")
    math_test()
    final5_vs_final4()
