"""Report figures, second pass: RQ1, RQ3, the IS-ratio fix, and the three
regenerated handoff-rl plots, all in one shared style. CPU only, no generation.

Shared style, fixed once here and used by every figure:
  white surface, DejaVu Sans throughout, 300 dpi, drawn at half-page width
  (4.6 in) so nothing is downscaled in the report;
  RED #b3121f = the highlighted series, greys for everything else.

Palette checked with the data-viz validator's computable checks (ported to
Python because this box has node 10, which cannot load the ESM script):
  #b3121f / #595959 / #8a8a8a on #ffffff
  worst normal-vision OKLab dE 16.9 (floor 15)   PASS
  worst CVD dE (min protan, deutan) 9.8 (target 8)  PASS
  contrast vs surface 6.95 / 7.00 / 3.45 : 1     PASS
A fourth grey cannot be added without breaking one of those two floors, so
is_ratio.png uses ONE grey for "before the fix" and separates the four runs
inside it by dash pattern plus a direct label at each line's right end.
"""
import json, math, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import C_BIG_BIG, ROOT, RUNS, TABLES, read_jsonl
from plots import separate

OUT = Path.home() / "outbox" / "2026-12-07_report-figs2"
REPO_MAIN = Path("/tmp/claude-1020/figs2/main")   # read-only worktree, origin/main
REPO_COOP = Path("/tmp/claude-1020/figs2/repo")   # read-only clone, origin/rl-cooperation
SCORED = ROOT / "results" / "scored"
AUDIT = ROOT / "audit"

SURFACE = "#ffffff"
RED = "#b3121f"
G1, G2 = "#595959", "#8a8a8a"
INK, INK2, GRID, FAINT = "#111111", "#5c5c5c", "#e2e2e2", "#9a9a9a"
W = 4.6                                              # half a page width, inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.6,
    "figure.dpi": 300, "savefig.dpi": 300,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.linewidth": 0.7,
    "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8, "axes.titlesize": 8.6, "axes.labelsize": 7.6,
})


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, axis=grid, color=GRID, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.7)


def save(fig, name, caption=None, rect=(0, 0, 1, 1)):
    if caption:
        fig.text(0.015, 0.012, caption, fontsize=5.9, color=FAINT,
                 va="bottom", linespacing=1.45)
    fig.tight_layout(rect=rect)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"  wrote {name}")


def smooth(y, k=9):
    y = np.asarray(y, float)
    if len(y) < 3:
        return y
    h = k // 2
    return np.array([np.nanmean(y[max(0, i - h):min(len(y), i + h + 1)])
                     for i in range(len(y))])


def is_series(runlog):
    """TRL's per-step sampling/importance_sampling_ratio/mean, from the run log."""
    import re
    t = (AUDIT / runlog).read_text(errors="replace")
    return [float(x) for x in
            re.findall(r"importance_sampling_ratio/mean': '([-\d.eE+]+)'", t)]


# ---------------------------------------------------------------- 1. overview
def overview():
    fig, ax = plt.subplots(figsize=(W, 2.75))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    fig.patch.set_facecolor(SURFACE)

    def box(x, y, w, h, text, edge=G1, lw=0.9, fs=7.0, bold=False, tc=INK):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=SURFACE, edgecolor=edge,
                                   linewidth=lw, zorder=3, joinstyle="round"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, zorder=4, linespacing=1.5,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, col=G2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=col, linewidth=0.9,
                                    shrinkA=0, shrinkB=0, mutation_scale=8), zorder=2)

    box(2, 74, 35, 16, "Question\n(a math problem)")
    box(53, 74, 45, 16, "Who should answer?", edge=RED, lw=1.3, bold=True, tc=RED)
    arrow(37, 82, 53, 82)

    # elbow fan-out: one trunk from the decision box, two drops
    ax.plot([75.5, 75.5], [74, 68], color=G2, linewidth=0.9, zorder=2)
    ax.plot([21.5, 75.5], [68, 68], color=G2, linewidth=0.9, zorder=2)
    arrow(21.5, 68.6, 21.5, 61)
    arrow(75.5, 68.6, 75.5, 61)

    box(2, 42, 39, 19, "Small LLM\nlower cost\nlower accuracy")
    box(56, 42, 39, 19, "Large LLM\nhigher cost\nhigher accuracy")

    ax.plot([2, 98], [33, 33], color=GRID, linewidth=0.8, zorder=1)
    for i, (q, a) in enumerate((("When?", "before or during reasoning"),
                                ("How?", "restart or continue"),
                                ("Whom?", "choose a partner model"))):
        y = 23 - i * 10
        ax.text(2, y, q, fontsize=7.6, color=RED, fontweight="bold", va="center")
        ax.text(19, y, a, fontsize=7.2, color=INK2, va="center")

    ax.text(2, 96, "Handing a question to a bigger model: three open choices",
            fontsize=8.6, color=INK, va="center")
    save(fig, "overview.png", rect=(0, 0, 1, 1))


# ------------------------------------------------------------- 2. rq1_router
def rq1_router():
    d = json.load(open(REPO_MAIN / "experiments/gateway_final/artifacts/freeze-v1"
                                   "/final-results.json"))["estimates"]
    ref = d["7b_cost"]["mean"]
    pts = [("Qwen2.5-3B alone", d["3b_accuracy"], d["3b_cost"], G1, "o", 22,
            (7, -15), "left"),
           ("question-only router", d["gateway_accuracy"], d["gateway_cost"], RED, "D",
            32, (8, -16), "left"),
           ("Qwen2.5-7B alone", d["7b_accuracy"], d["7b_cost"], G1, "o", 22,
            (-12, 0), "right")]
    fig, ax = plt.subplots(figsize=(W, 3.1))
    style(ax, grid="both")

    x0, y0 = 100 * pts[0][2]["mean"] / ref, 100 * pts[0][1]["mean"]
    x2, y2 = 100 * pts[2][2]["mean"] / ref, 100 * pts[2][1]["mean"]
    ax.plot([x0, x2], [y0, y2], color=G2, linewidth=1.1, linestyle=(0, (4, 2.5)),
            zorder=3)
    xm = x0 + (x2 - x0) * 0.30
    ax.annotate("random split at equal cost",
                (xm, y0 + (y2 - y0) * 0.30), textcoords="offset points",
                xytext=(0, -12), fontsize=6.5, color=G2, ha="center", rotation=14,
                rotation_mode="anchor")

    for lab, acc, cost, col, mk, sz, off, ha in pts:
        x = 100 * cost["mean"] / ref
        y, lo, hi = 100 * acc["mean"], 100 * acc["ci95"][0], 100 * acc["ci95"][1]
        ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="none", ecolor=col,
                    elinewidth=1.1, capsize=2.2, capthick=1.1, zorder=6)
        ax.scatter([x], [y], s=sz, marker=mk, color=col, edgecolor=SURFACE,
                   linewidths=0.8, zorder=8)
        ax.annotate(f"{lab}\n{y:.1f}%  at {x:.0f}% of 7B cost", (x, y),
                    textcoords="offset points", xytext=off, fontsize=6.5,
                    color=col if col == RED else INK2, linespacing=1.4, ha=ha,
                    fontweight="bold" if col == RED else "normal", zorder=9)

    ax.set_xlabel("compute   (% of always using the 7B)")
    ax.set_ylabel("MATH test accuracy (%)")
    ax.set_title("RQ1: a question-only router, held out on 1,400 MATH questions",
                 fontsize=7.9)
    ax.set_xlim(26, 114); ax.set_ylim(62.5, 80.5)
    save(fig, "rq1_router.png",
         "Bars are 95% intervals over 5 fresh launches, resampling launch blocks and "
         "questions.\nAt its own cost the router scored +0.06 accuracy points against a "
         "blind mixture of the\ntwo models (paired 95% interval -1.14 to +1.43): it "
         "matches the dashed line, it does not beat it.",
         rect=(0, 0.155, 1, 1))


# --------------------------------------------------------------- 3. is_ratio
def is_ratio():
    runs = [("final2  lambda=0.1, 400 steps", "final2-lam01.runlog", (0, (1, 1.5))),
            ("final3  run D, 100 steps", "final3-runD.runlog", (0, (4, 2))),
            ("final4  lambda=0.1, 100 steps", "final4-final4-lam0.1.runlog",
             (0, (6, 1.6, 1.2, 1.6))),
            ("final6  seed 50205, 25 steps", "final6-seed50205.runlog",
             (0, (2.5, 1.4, 1, 1.4)))]
    fig, ax = plt.subplots(figsize=(W, 2.95))
    style(ax, grid="y")
    ax.axhline(1.0, color=INK2, linewidth=0.9, linestyle=(0, (3, 2)), zorder=4)
    ax.annotate("1.0  on-policy: what it should be", (0.02, 1.0),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", fontsize=6.3, color=INK2)

    for lab, log, dash in runs:
        y = np.array(is_series(log), float)
        x = np.arange(len(y))
        ax.plot(x, y, color=G2, linewidth=0.4, alpha=0.30, zorder=3)
        ax.plot(x, smooth(y, 9), color=G1, linewidth=1.0, linestyle=dash, zorder=5,
                label=lab)
    y = np.array(is_series("final7-lam0.1.runlog"), float)
    ax.plot(np.arange(len(y)), y, color=RED, linewidth=0.5, alpha=0.45, zorder=6)
    ax.plot(np.arange(len(y)), smooth(y, 5), color=RED, linewidth=1.8, zorder=7,
            label="final7  lambda=0.1, AFTER the fix")
    ax.annotate("final7", (len(y) - 1, smooth(y, 5)[-1]), textcoords="offset points",
                xytext=(5, 7), fontsize=6.6, color=RED, fontweight="bold", va="center")

    ax.set_yscale("log")
    ax.set_ylim(8e-4, 3.0)
    ax.set_xlim(-6, 420)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("importance-sampling ratio (mean)")
    ax.set_title("Importance-sampling ratio before and after the fix", fontsize=8.2)
    leg = ax.legend(frameon=False, loc="center left", ncol=1, handlelength=2.8,
                    labelspacing=0.3, bbox_to_anchor=(0.03, 0.50))
    for t in leg.get_texts():
        t.set_color(INK2)
    leg.get_texts()[-1].set_color(RED)
    save(fig, "is_ratio.png",
         "Thin: per step. Thick: 9-step moving average. TRL multiplies each completion's "
         "policy-gradient loss by this\nratio. The rollout never asked vLLM for sampling "
         "logprobs, so every one was recorded as 0.0 and the weight\nbecame the "
         "completion's own probability: about 2e-03 on average across final2-final6. "
         "Asking for them\n(commit 7c16c52) brings it to 0.89.",
         rect=(0, 0.19, 1, 1))


# ------------------------------------------------------------- 4. rq3_oracle
def rq3_oracle():
    R = REPO_COOP / "experiments/rl_cooperation/results/full"
    e1 = json.load(open(R / "e1_exploratory.json"))
    probe = json.load(open(R / "probe_tests.json"))
    partner = json.load(open(R / "partner_tests.json"))
    w1 = json.load(open(R / "wave1_tests.json"))["E2"]["e2-v3-l0.3"]
    pp = pd.read_csv(R / "probe_policies.csv")
    oracle = float(pp[(pp.kind == "after") & (pp["lambda"] == 0.3)].oracle_gain_x100.iloc[0])

    def tri(d):
        return d["mean"], d["lo"], d["hi"]

    pr = e1["paired_test_reward"]
    def tri3(k):
        d = pr[k]
        return d["diff_x100"], d["lo_x100"], d["hi_x100"]
    a1, s3 = tri3("A1_minus_small_alone"), tri3("S3_minus_small_alone")
    # wave-1 GRPO: reward CI across its 3 seeds, shifted by the never-handoff reward
    never = w1["test_reward"]["mean"] - w1["minus_never_x100"] / 100.0
    grpo = (w1["minus_never_x100"],
            100 * (w1["test_reward"]["lo"] - never),
            100 * (w1["test_reward"]["hi"] - never))

    rows = [("question-based routing\n(E1 A1, at the start)", a1, G2),
            ("confidence-based handoff\n(E1 S3, optimal stopping)", s3, G2),
            ("GRPO handoff\n(wave 1, E2 V3)", grpo, G2),
            ("small-model hidden-state probe", tri(probe["outcome1_hidden_minus_never"]), G2),
            ("both-model hidden-state probes\n(7B cascade)", tri(partner["P1_cascade_minus_never"]), G2),
            ("perfect allocation (oracle)", (oracle, None, None), RED)]

    fig, ax = plt.subplots(figsize=(W, 3.5))
    style(ax, grid="x")
    ys = np.arange(len(rows))[::-1]
    for y, (lab, v, col) in zip(ys, rows):
        m, lo, hi = v
        ax.barh([y], [m], height=0.56, color=col, edgecolor=SURFACE, linewidth=1.0,
                zorder=5)
        if lo is not None:
            ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK2,
                        elinewidth=0.9, capsize=2.0, capthick=0.9, zorder=7)
        txt = f"{m:+.1f}" + ("" if lo is None else f"   [{lo:+.1f}, {hi:+.1f}]")
        ax.annotate(txt, (m + 0.4 if lo is None else 2.6, y), fontsize=6.4,
                    color=col if col == RED else INK2, va="center", ha="left")
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=6)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.3, color=INK2,
                       linespacing=1.3)
    ax.set_xlim(-3.0, 21.5)
    ax.set_xlabel("reward x 100 gained over never handing off\n"
                  "(MATH test, 4,500 questions, lambda = 0.3)")
    ax.set_title("RQ3: how much of the available gain is captured", fontsize=8.2)
    save(fig, "rq3_oracle.png",
         "Reward = 1[correct] - lambda x cost / C-bar, with C-bar = 3,101. The oracle "
         "picks the better of the two\nrecorded outcomes per question, so it is a "
         "deterministic upper bound and carries no interval.\nEvery learned or heuristic "
         "policy lands within about two points of zero.",
         rect=(0, 0.155, 1, 1))


# ------------------------------------------------------------ 5. rq3_partner
def rq3_partner():
    rows = [("code-writing 7B", 4.8, 0.35, RED),
            ("Qwen 7B", 1.6, 0.51, G1),
            ("DeepSeek-Math 7B", 0.5, 0.52, G2)]
    fig, ax = plt.subplots(figsize=(W, 2.45))
    style(ax, grid="x")
    ys = np.arange(len(rows))[::-1]
    for y, (lab, g, sim, col) in zip(ys, rows):
        ax.barh([y], [g], height=0.50, color=col, edgecolor=SURFACE, linewidth=1.0,
                zorder=5)
        ax.annotate(f"+{g:.1f}", (g + 0.15, y), fontsize=6.6, va="center", ha="left",
                    color=col if col == RED else INK2)
        ax.annotate(f"{sim:.2f}", (8.4, y), fontsize=6.6, va="center", ha="right",
                    color=col if col == RED else INK2)
    ax.annotate("failure\nsimilarity", (8.4, len(rows) - 0.68), fontsize=6.2,
                va="bottom", ha="right", color=FAINT, linespacing=1.3)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.0, color=INK2)
    ax.set_xlim(0, 8.6); ax.set_ylim(-0.6, len(rows) + 0.05)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("accuracy gain over random handoff (points)")
    ax.set_title("RQ3: whom to ask \u2014 a less similar partner helps more",
                 fontsize=8.2)
    save(fig, "rq3_partner.png",
         "Poster values. This experiment is NOT in the team repository on any of its\n"
         "nine branches (searched for the model names, 'similarity', and a partner-sweep\n"
         "result file), so the bars are transcribed from the poster and carry no intervals.",
         rect=(0, 0.21, 1, 1))


# ------------------------------------------------- 6-7. the training curves
def curves(runs, title, fname, caption, nmax=None):
    fig, axes = plt.subplots(3, 1, figsize=(W, 4.9), sharex=True)
    for a in axes:
        style(a, grid="y")
    for lab, run, col, lw in runs:
        f = RUNS / run / "rollout_stats.json"
        if not f.exists():
            print(f"  [skip] {run}")
            continue
        d = json.load(open(f))["steps"]
        x = np.array([s["step"] for s in d])
        for a, y in zip(axes, [
                np.array([100.0 * s["chosen"] / s["n"] for s in d], float),
                np.array([s["mean_reward"] for s in d], float),
                np.array([s.get("kl_to_start", np.nan) for s in d], float)]):
            a.plot(x, y, color=col, linewidth=0.5, alpha=0.22, zorder=3)
            a.plot(x, smooth(y), color=col, linewidth=lw, zorder=5, label=lab)
    axes[0].set_ylabel("handoff rate (%)")
    axes[1].set_ylabel("mean reward")
    axes[2].set_ylabel("KL to start (k3)")
    axes[2].set_yscale("symlog", linthresh=1e-4)
    axes[0].set_title(title)
    axes[-1].set_xlabel("GRPO step")
    if nmax:
        axes[0].set_xlim(-1, nmax)
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + (hi - lo) * 0.50)
    leg = axes[0].legend(frameon=False, ncol=2, loc="upper left", labelspacing=0.25,
                         columnspacing=1.2, handlelength=1.8)
    for t in leg.get_texts():
        t.set_color(INK2)
    save(fig, fname, caption, rect=(0, 0.125, 1, 1))


def math_test():
    t = pd.read_csv(TABLES / "test_main.csv")
    t = t[t.dataset == "math"].set_index("system")
    f4 = pd.read_csv(TABLES / "final4_test_main.csv")
    f4 = f4[f4.dataset == "math"].set_index("system")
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

    fig, ax = plt.subplots(figsize=(W, 3.3))
    style(ax, grid="both")
    ax.plot(rx, ry, color=G2, linewidth=1.2, linestyle=(0, (4, 2.5)), zorder=4,
            label="same-rate random routing")

    anns, xy = [], []

    def pt(x_, y_, col, mk, sz, note, dx=6, dy=5, ha="left", bold=False):
        ax.scatter([x_], [y_], s=sz, marker=mk, color=col, edgecolor=SURFACE,
                   linewidths=0.8, zorder=8)
        anns.append(ax.annotate(note, (x_, y_), textcoords="offset points",
                                xytext=(dx, dy), fontsize=6.1, ha=ha, zorder=9,
                                color=col if col == RED else INK2,
                                fontweight="bold" if bold else "normal"))
        xy.append((x_, y_))

    r = t.loc["1.5B alone"]
    pt(r.mean_cost, r.accuracy, G1, "o", 16, f"1.5B alone  {r.accuracy:.1f}%", 6, -10)
    r = t.loc["7B alone"]
    pt(r.mean_cost, r.accuracy, G1, "o", 16, f"7B alone  {r.accuracy:.1f}%", -6, -11,
       "right")
    r = t.loc["R-immediate"]
    pt(r.mean_cost, r.accuracy, G1, "*", 46,
       f"R-immediate (warm-up)  {r.handoff_rate_pct:.1f}%  {r.accuracy:.1f}%", 6, -11)
    r = t.loc["runA ckpt100"]
    pt(r.mean_cost, r.accuracy, G1, "D", 18,
       f"final3 runA ckpt100  {r.handoff_rate_pct:.1f}%  {r.accuracy:.1f}%", -7, -11,
       "right")
    for s_ in f4.index:
        if not s_.startswith("lam "):
            continue
        lam = s_.split()[1]; r = f4.loc[s_]
        hot = lam == "0.1"
        pt(r.mean_cost, r.accuracy, RED if hot else G2, "o", 32 if hot else 18,
           (f"final4 lambda={lam}\n{r.handoff_rate_pct:.1f}% handoff  {r.accuracy:.1f}%"
            if hot else
            f"final4 lambda={lam}  {r.handoff_rate_pct:.1f}% handoff  {r.accuracy:.1f}%"),
           7, 4 if hot else -11, bold=hot)
    r = t.loc["Router 2 @29.4%"]
    pt(r.mean_cost, r.accuracy, G1, "P", 20,
       f"Router 2 @29.4%, DEV-fitted  {r.accuracy:.1f}%", -7, 9, "right")

    ax.set_xlabel("mean cost per question   (small tokens x 1  +  7B tokens x 5)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("MATH TEST (4,500), restart mode, held-out split", fontsize=8.2)
    lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi - lo) * 0.24, hi + (hi - lo) * 0.10)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi - lo) * 0.26, hi + (hi - lo) * 0.10)
    leg = ax.legend(frameon=False, loc="upper left", handlelength=2.4)
    for tx in leg.get_texts():
        tx.set_color(INK2)
    if anns:
        separate(fig, ax, anns, xy, step=3, radius=7)
    save(fig, "final4_math_test.png",
         "Every handoff is answered by the 7B from scratch. A system beats random routing "
         "only ABOVE the\ndashed line at its own cost. The red point is the best "
         "checkpoint: +2.25 points over same-rate\nrandom [+1.20, +3.27]. Three later "
         "seeds of that same setting gave +2.20, +0.54 and -0.20.",
         rect=(0, 0.155, 1, 1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    overview()
    rq1_router()
    is_ratio()
    rq3_oracle()
    rq3_partner()
    curves([("A  lr 2e-4, b 0.04, cap 512", "final3-runA", G1, 1.3),
            ("B  lr 2e-4, b 0, cap 512", "final3-runB", G2, 1.3),
            ("C  lam 0.3, b 0, cap 2048", "final3-runC", "#2b2b2b", 1.3),
            ("D  lam 0.3, b 0.04, cap 2048", "final3-runD", RED, 1.8)],
           "final3 training curves: runs A-D (before the IS fix)",
           "final3_curves.png",
           "Thin: per step. Thick: 9-step moving average. KL axis is symlog.\n"
           "B and C have beta=0 and both diverged to a one-token policy (KL ~27);\n"
           "A and D have beta=0.04 and stayed near the start point (KL ~0.002).\n"
           "D is the run whose step-25 checkpoint went to the test set.")
    curves([("lambda=0.1", "final4-lam0.1", RED, 1.8),
            ("lambda=0.3", "final4-lam0.3", G1, 1.3),
            ("lambda=1.0", "final4-lam1.0", G2, 1.3)],
           "final4 training curves: the clean lambda sweep (before the IS fix)",
           "final4_curves.png",
           "Thin: per step. Thick: 9-step moving average. KL axis is symlog.\n"
           "A 10x change in lambda separates the reward clearly but leaves the\n"
           "handoff rate essentially unchanged.")
    math_test()
