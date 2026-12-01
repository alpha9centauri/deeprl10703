"""GRPO training curves: reward, handoff rate and forced share over steps."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import ROOT, RUNS
sys.path.insert(0, str(ROOT / "scripts"))
from plots import INK, INK2, SURFACE, S1, S2, S3, style

PLOTS = ROOT / "plots"


def smooth(y, k=9):
    """Centred moving average that does not fake a collapse at the edges.

    np.convolve(..., mode="same") zero-pads, which drags the first and last few
    points toward zero and reads as a real drop. This averages over whatever
    window is actually available instead.
    """
    y = np.asarray(y, float)
    if len(y) < 3:
        return y
    h = k // 2
    return np.array([y[max(0, i - h):min(len(y), i + h + 1)].mean()
                     for i in range(len(y))])


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "e3-grpo"
    d = json.load(open(RUNS / run / "rollout_stats.json"))["steps"]
    st = np.array([x["step"] for x in d])
    rw = np.array([x["mean_reward"] for x in d])
    ac = np.array([x["acc"] for x in d])
    hf = np.array([100.0 * x["handoffs"] / x["n"] for x in d])
    fo = np.array([100.0 * x["forced"] / x["n"] for x in d])
    ck = np.array([100.0 * (x["handoffs"] - x["forced"]) / x["n"] for x in d])

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.2, 6.4), dpi=200, sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1]})
    fig.patch.set_facecolor(SURFACE)
    for ax in (a1, a2):
        style(ax)
    a1.scatter(st, rw, s=8, color=S1, alpha=0.30, zorder=3)
    a1.plot(st, smooth(rw), color=S1, linewidth=2.0, zorder=4, label="mean reward")
    a1.scatter(st, ac, s=8, color=S2, alpha=0.30, zorder=3)
    a1.plot(st, smooth(ac), color=S2, linewidth=2.0, zorder=4, label="accuracy")
    a1.set_ylabel("reward / accuracy", fontsize=9.5, color=INK2)
    a1.set_title("GRPO pilot — reward, and where the handoffs come from",
                 fontsize=12, color=INK, pad=12, loc="left")
    a2.plot(st, smooth(hf), color=S3, linewidth=2.0, zorder=4,
            label="handoff rate (all)")
    a2.plot(st, smooth(ck), color=S1, linewidth=2.0, zorder=4,
            label="chosen by the policy")
    a2.plot(st, smooth(fo), color=S2, linewidth=2.0, linestyle="--", zorder=4,
            label="forced by epsilon")
    a2.axvline(100, color="#8a887f", linewidth=1.0, linestyle=":", zorder=2)
    a2.annotate("epsilon reaches 0", (100, a2.get_ylim()[0]), xytext=(6, 10),
                textcoords="offset points", fontsize=7.5, color=INK2)
    a2.set_ylabel("% of rollouts", fontsize=9.5, color=INK2)
    a2.set_xlabel("training step", fontsize=9.5, color=INK2)
    for ax in (a1, a2):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (hi - lo) * 0.16)      # room for the legend row
        leg = ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
        for t in leg.get_texts():
            t.set_color(INK2)
    fig.tight_layout()
    out = PLOTS / f"main1_{run}_training.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")
    # a compact table for the report
    import pandas as pd
    rows = []
    for lo in range(0, int(st.max()) + 1, 25):
        m = (st >= lo) & (st < lo + 25)
        if m.sum():
            rows.append({"steps": f"{lo}-{lo+24}", "n": int(m.sum()),
                         "reward": round(float(rw[m].mean()), 4),
                         "accuracy": round(float(ac[m].mean()), 4),
                         "handoff_pct": round(float(hf[m].mean()), 2),
                         "policy_chosen_pct": round(float(ck[m].mean()), 2),
                         "forced_pct": round(float(fo[m].mean()), 2),
                         "mean_cost": round(float(np.mean(
                             [x["mean_cost"] for x, mm in zip(d, m) if mm])), 1)})
    pd.DataFrame(rows).to_csv(ROOT / "tables" / f"main1_{run}_training.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
