"""final5 training curves, grpo next to final4's dapo at the same lambdas."""
import json, sys
from pathlib import Path
import ast
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import ROOT, RUNS
sys.path.insert(0, str(ROOT / "scripts"))
from plots import INK, INK2, SURFACE, S1, S3, style

PLOTS = ROOT / "plots"; REF = "#8a887f"
COL = {"0.1": S1, "1.0": S3}


def smooth(y, k=5):
    y = np.asarray(y, float)
    if len(y) < 3:
        return y
    h = k // 2
    return np.array([np.nanmean(y[max(0, i-h):min(len(y), i+h+1)]) for i in range(len(y))])


def trl_mean_len(runlog):
    """completions/mean_length per step, for runs predating the share logging."""
    out = []
    if not Path(runlog).exists():
        return out
    for line in open(runlog, errors="ignore"):
        i = line.find("{'loss'")
        if i < 0:
            continue
        try:
            d = ast.literal_eval(line[i:line.rindex("}") + 1])
        except Exception:
            continue
        out.append(float(d.get("completions/mean_length", float("nan"))))
    return out


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    panels = [("model-chosen handoff rate (%)", lambda s: 100*s["chosen"]/s["n"]),
              ("mixed groups (of 8)", lambda s: s["mixed_groups"]),
              ("handoff share of gradient weight (%)",
               lambda s: 100*s["handoff_weight_share_grpo"] if s.get("loss_type") == "grpo"
                         else 100*s.get("handoff_weight_share_dapo", np.nan)),
              ("mean reward", lambda s: s["mean_reward"])]
    fig, axes = plt.subplots(len(panels), 2, figsize=(12.4, 10.6), dpi=200,
                             sharex="col")
    fig.patch.set_facecolor(SURFACE)
    for col, (phase, lt, nmax) in enumerate((("final4", "dapo", 100), ("final5", "grpo", 50))):
        for lam in ("0.1", "1.0"):
            f = RUNS / f"{phase}-lam{lam}" / "rollout_stats.json"
            if not f.exists():
                continue
            d = json.load(open(f))["steps"]
            if phase == "final4":
                ml = trl_mean_len(ROOT / "audit" / f"final4-{phase}-lam{lam}.runlog")
                if not ml:
                    ml = trl_mean_len(ROOT / "audit" / f"final4-final4-lam{lam}.runlog")
                for k, s_ in enumerate(d):
                    if k < len(ml) and ml[k] == ml[k]:
                        s_["handoff_weight_share_dapo"] = (s_["handoffs"] * 4.0) / (s_["n"] * ml[k])
            x = np.array([s["step"] for s in d])
            for row, (lbl, fn) in enumerate(panels):
                a = axes[row][col]; style(a)
                y = np.array([fn(s) for s in d], float)
                a.plot(x, y, color=COL[lam], linewidth=0.8, alpha=0.25, zorder=3)
                a.plot(x, smooth(y), color=COL[lam], linewidth=2.0, zorder=5,
                       label=f"lambda={lam}")
                if col == 0:
                    a.set_ylabel(lbl, fontsize=8.5, color=INK2)
                a.set_xlim(-1, nmax)
                if row == 2:
                    a.set_yscale("symlog", linthresh=0.1)
        axes[0][col].set_title(
            f"{phase}: loss_type='{lt}'" + ("  (50 steps)" if lt == "grpo" else "  (100 steps)"),
            fontsize=11, color=INK, loc="left", pad=10)
        axes[-1][col].set_xlabel("GRPO step", fontsize=9.5, color=INK2)
    leg = axes[0][0].legend(frameon=False, fontsize=8.5, ncol=2, loc="best")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.suptitle("Same two lambdas under the two loss aggregations",
                 fontsize=13, color=INK, x=0.012, ha="left", y=0.985)
    fig.text(0.012, 0.012,
             "Thin: per step. Thick: 5-step moving average. Under 'grpo' the handoff "
             "decision carries ~23% of the gradient instead of ~0.4%, and lambda=0.1 "
             "extinguishes the action\nwithin four steps (mixed groups -> 0/8, from which "
             "it cannot recover). lambda=1.0 keeps routing. Both moved AGAINST their "
             "reward gradient. final5 lambda=1.0 was killed at step 29.",
             fontsize=7.5, color=REF, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.055, 1, 0.965))
    fig.savefig(PLOTS / "final5_curves.png", facecolor=SURFACE); plt.close(fig)
    print(f"wrote {PLOTS/'final5_curves.png'}")


if __name__ == "__main__":
    main()
