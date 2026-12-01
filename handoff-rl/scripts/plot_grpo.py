"""Week 2b: the GRPO smoke-test reward curve.

Two measures on one chart would need two y-scales, which is never acceptable, so
reward and KL are drawn as stacked panels sharing the step axis.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, ROOT
from plots import INK, INK2, SURFACE, S1, S2, style

OUT = ROOT / "runs" / "grpo-smoke"


def main():
    hist = json.load(open(OUT / "log_history_grpo-smoke.json"))
    steps = [h["step"] for h in hist if "reward" in h]
    reward = [h["reward"] for h in hist if "reward" in h]
    kl = [h.get("kl", 0.0) for h in hist if "reward" in h]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.6, 5.6), dpi=200, sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    fig.patch.set_facecolor(SURFACE)
    for ax in (a1, a2):
        style(ax)
    a1.plot(steps, reward, color=S1, linewidth=2.0, solid_capstyle="round")
    a1.scatter(steps, reward, s=14, color=S1, edgecolor=SURFACE, linewidths=0.6, zorder=4)
    a1.set_ylabel("mean reward\n(fraction correct)", fontsize=9.5, color=INK2)
    a1.set_title("GRPO smoke test - Qwen2.5-1.5B-Instruct on GSM8K train",
                 fontsize=12, color=INK, pad=12, loc="left")
    a2.plot(steps, kl, color=S2, linewidth=2.0, solid_capstyle="round")
    a2.scatter(steps, kl, s=14, color=S2, edgecolor=SURFACE, linewidths=0.6, zorder=4)
    a2.set_ylabel("KL to reference", fontsize=9.5, color=INK2)
    a2.set_xlabel("training step", fontsize=9.5, color=INK2)
    for ax, lab in ((a1, "reward"), (a2, "KL")):
        ax.annotate(lab, (0.995, 0.92), xycoords="axes fraction", ha="right",
                    fontsize=9, color=INK2)
    fig.tight_layout()
    out = PLOTS / "w2b_grpo_reward.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")
    for s in (1, 10, 25, 50):
        m = [h for h in hist if h.get("step") == s and "reward" in h]
        if m:
            print(f"  step {s:3d}: reward {m[0]['reward']:.4f}  kl {m[0].get('kl',0):.6f}")


if __name__ == "__main__":
    main()
