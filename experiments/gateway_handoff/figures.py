"""Vector figures of the held-out cost–accuracy frontier and paired differences."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from data import HERE, load

RESULT = HERE / "results"
COLORS = {"gateway": "#0072B2", "handoff": "#D55E00", "combined": "#008568",
          "native": "#7954A1", "control": "#596168"}
NAMES = {"gateway": "Gateway", "handoff": "Handoff", "combined": "Combined"}


def paired(ax, result, pairs):
    table = {(r["first"], r["second"]): r for r in result["comparisons"]}
    for i, (a, b, label) in enumerate(pairs):
        row = table[a, b]
        x = 100*row["difference"]
        lo, hi = 100*np.array(row["ci95"])
        c = COLORS.get(a, COLORS["control"])
        ax.plot([lo, hi], [i, i], c=c, lw=1.4, solid_capstyle="round")
        ax.scatter(x, i, c=c, s=23, zorder=3)
    ax.set_yticks(range(len(pairs)), [r[2] for r in pairs])
    ax.set_ylim(len(pairs)-0.45, -0.55)
    ax.axvline(0, lw=0.8, color="#444444", ls="--", zorder=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel("Accuracy difference (percentage points)")
    ax.grid(axis="x", lw=0.4, alpha=0.35)


def render(result):
    plt.rcParams.update({"font.family":"DejaVu Serif", "font.size":8, "axes.labelsize":8,
                         "axes.titlesize":9, "axes.titleweight":"bold", "axes.spines.top":False,
                         "axes.spines.right":False, "axes.linewidth":0.65, "xtick.labelsize":7.5,
                         "ytick.labelsize":7.5, "legend.fontsize":7, "pdf.fonttype":42,
                         "ps.fonttype":42, "savefig.bbox":"tight"})
    workers, systems = result["workers"], result["systems"]
    scale = workers["large"]["cost"]
    frac = 100*result["target"]/scale
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1,2.65), gridspec_kw={"width_ratios":[1.22, 1]})
    fig.subplots_adjust(wspace=0.79, bottom=0.20)
    left.axvline(frac, color="#969696", ls=":", lw=0.9)
    for name, marker in (("gateway","o"),("handoff","s"),("combined","D")):
        curves = systems[name]["frontier_by_seed"]
        costs = np.mean([s["cost"] for s in curves], axis=0)*100/scale
        accs = np.mean([s["accuracy"] for s in curves], axis=0)*100
        left.plot(costs, accs, color=COLORS[name], lw=1.55, label=NAMES[name])
        left.scatter(frac, 100*systems[name]["matched"]["accuracy"], color=COLORS[name],
                     s=20, marker=marker, edgecolor="white", linewidth=0.45, zorder=4)
    small, big, native = (workers[k] for k in ("small","large","native"))
    left.plot([100*small["cost"]/scale, 100], [100*small["accuracy"],100*big["accuracy"]],
              color=COLORS["control"], ls="--", lw=1, label="Random")
    left.scatter(100*native["cost"]/scale, 100*native["accuracy"], color=COLORS["native"],
                 marker="*", s=46, zorder=5, label="Native handoff")
    left.set(xlabel="Weighted output cost (% of direct 7B)", ylabel="MATH accuracy (%)")
    left.set_title("(a) Cost–accuracy frontier", loc="left")
    left.legend(frameon=False, loc="lower right", handlelength=1.6)
    left.grid(axis="y", lw=0.4, alpha=0.35)
    right.set_title("(b) Primary contrasts", loc="left")
    paired(right, result, [("gateway","random","Gateway − random"), ("combined","gateway","Combined − gateway"),
                           ("combined","handoff","Combined − handoff")])
    save_figure(fig, "gateway-handoff")
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1,2.75), gridspec_kw={"width_ratios":[1, 0.90]})
    fig.subplots_adjust(wspace=0.65, bottom=0.23, left=0.15)
    left.set_title("(a) What changed accuracy?", loc="left")
    paired(left, result, [("gateway","warm","Gateway − warm-up"),("gateway","sft","Gateway − cont. SFT"),
                          ("gateway","grpo","Gateway − GRPO"),("gateway","a1","Gateway − A1"),
                          ("handoff","handoff_masked","Handoff − masked"),("combined","combined_masked","Combined − masked")])
    right.set_title("(b) When did 7B take over?", loc="left")
    order = ["gateway", "handoff", "combined"]
    early = np.array([systems[k]["matched"]["early"] for k in order])*100
    late = np.array([systems[k]["matched"]["late"] for k in order])*100
    right.barh(range(3), early, color="#4477AA", height=0.53, label="At entry")
    right.barh(range(3), late, left=early, color="#EEAA44", hatch="//", edgecolor="#664400",
               linewidth=0.45, height=0.53, label="At 256 tokens")
    right.set_yticks(range(3), [NAMES[k] for k in order])
    right.set_ylim(3.05,-0.6)
    right.set_xlim(0, min(100,10*np.ceil((early+late).max()/10)+5))
    right.set_xlabel("Share of all test questions (%)")
    right.legend(loc="lower left", frameon=False, ncol=2, columnspacing=0.9, handlelength=1.1)
    save_figure(fig, "gateway-controls")
    followup_path = RESULT/"worker-estimates.json"
    if followup_path.exists():
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.8))
        fig.subplots_adjust(wspace=0.95,bottom=0.31,top=0.80)
        axes[0].set_title("(a) Laya alone\nOriginal MATH test ($n=4{,}500$)",loc="left")
        paired(axes[0],result,[("gateway","random","Gateway − random"),("handoff","random","Handoff − random"),
                             ("combined","random","Combined − random"),("a1","random","Worker probe − random")])
        axes[1].set_title("(b) Worker-informed Laya\nDisjoint MATH sample ($n=3{,}494$)",loc="left")
        paired(axes[1],load(followup_path),[("gateway","random","Gateway − random"),("handoff","random","Handoff − random"),
                                           ("combined","random","Combined − random"),("gateway","prior_gateway","Gateway − its prior")])
        bounds=[ax.get_xlim() for ax in axes]
        for ax in axes:
            ax.set_xlim(min(x[0] for x in bounds),max(x[1] for x in bounds))
        fig.text(0.5,0.025,"Paired 95% intervals at 56.5% of direct 7B weighted output cost.",
                 ha="center",fontsize=7.5)
        save_figure(fig,"poster-summary")


def save_figure(fig, name):
    fig.savefig(RESULT/f"{name}.pdf", metadata={"CreationDate":None})
    fig.savefig(RESULT/f"{name}.png", dpi=220)
    plt.close(fig)


def training_diagnostic():
    audit = load(RESULT / "training-audit.json")["followup"]["arms"]
    gateway, combined = (audit[k]["mean"] for k in ("gateway", "combined"))
    early = combined["early_rescue"] - combined["early_harm"] - gateway["early_rescue"] + gateway["early_harm"]
    late = combined["late_rescue"] - combined["late_harm"]
    diff = 100 * np.array([early, late, early + late])
    budget = load(RESULT / "budget-pilot.json")
    prefix = load(RESULT / "prefix-pilot.json")
    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 8, "axes.titlesize": 9,
                         "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.65, "pdf.fonttype": 42, "savefig.bbox": "tight"}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.5), layout="constrained")
        left.set_title("(a) Combined minus gateway\nMATH follow-up ($n=3{,}494$)", loc="left")
        left.axvline(0, lw=0.75, color="#555555", zorder=0)
        left.barh([0, 1, 2], diff, height=0.46, color=[COLORS["gateway"], COLORS["handoff"], COLORS["control"]])
        for i, x in enumerate(diff):
            left.text(x + (0.06 if x >= 0 else -0.06), i, f"{x:+.2f}",
                      ha="left" if x >= 0 else "right", va="center", fontsize=7.5)
        left.set(yticks=[0, 1, 2], yticklabels=["Entry switches", "Late switches", "Total"],
                 ylim=(2.65, -0.65), xlim=(-2.25, 2.25), xticks=[-2, -1, 0, 1, 2],
                 xlabel="Contribution to accuracy difference (pp)")
        right.set_title("(b) Training and checkpoint pilots\nMATH development ($n=1{,}000$)", loc="left")
        result = {"comparisons": budget["comparisons"] + prefix["comparisons"]}
        paired(right, result, [("budget", "fixed_price", "Budget-targeted RL"),
                               ("conditional_checkpoint", "marginal_checkpoint", "Refit late cutoff"),
                               ("combined_prefix", "combined_prompt", "Add worker state"),
                               ("combined_prefix", "gateway", "New combined vs. gateway")])
        right.set_xlabel("Accuracy difference (pp), paired 95% interval")
        save_figure(fig, "training-diagnostic")


if __name__ == "__main__":
    render(load(RESULT/"estimates.json"))
    if (RESULT / "prefix-pilot.json").is_file():
        training_diagnostic()
