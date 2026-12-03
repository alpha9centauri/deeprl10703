"""Draw vector figures at their final ICML column widths from results.json."""

import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "results.json").read_text())
G = DATA["gateway"]
BLUE, ORANGE, TEAL, BLACK, GRAY = "#17638b", "#ad4d19", "#087565", "#262626", "#666666"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
    }
)


def save(fig, name):
    fig.savefig(HERE / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def panel(ax, letter):
    ax.text(0, 1.025, "(" + letter + ")", transform=ax.transAxes, fontweight="bold", va="bottom")


def interval(ax, y, mean, bounds, color=BLUE, marker="o"):
    ax.errorbar(
        mean,
        y,
        xerr=[[mean - bounds[0]], [bounds[1] - mean]],
        fmt=marker,
        color=color,
        ms=4.5,
        capsize=2.2,
        lw=1.2,
        zorder=3,
    )


def operating_points():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.5), layout="constrained", gridspec_kw={"wspace": 0.12})
    for policy, label, color, marker, style in [
        ("small", "1.5B", GRAY, "^", "--"),
        ("medium", "3B", TEAL, "s", "-"),
        ("large", "7B", BLUE, "o", "-"),
        ("conf3", "Confidence", ORANGE, "D", "-."),
        ("gw3", "Laya", BLACK, "x", ":"),
    ]:
        rows = [r for r in DATA["hard_cap"] if r["dataset"] == "math" and r["condition"] == policy]
        a.plot(
            range(3),
            [float(r["accuracy"]) for r in rows],
            label=label,
            c=color,
            marker=marker,
            ls=style,
            ms=4,
            lw=1.1,
        )
    a.set(
        xticks=range(3),
        xticklabels=["1,024", "2,048", "4,096"],
        ylim=(4, 84),
        ylabel="Accuracy (%)",
        xlabel="Hard cap (weighted units / question)",
    )
    a.legend(ncol=2, frameon=False, loc="lower right", columnspacing=0.9, handlelength=1.6, borderpad=0)
    panel(a, "a")
    e = G["confirmed"]
    c7 = e["7b_cost"]["mean"]
    x3 = 100 * e["3b_cost"]["mean"] / c7
    y3 = 100 * e["3b_accuracy"]["mean"]
    y7 = 100 * e["7b_accuracy"]["mean"]
    xg = 100 * e["cost_ratio"]["mean"]
    yg = 100 * e["gateway_accuracy"]["mean"]
    b.fill_between([35, 80], y7 - 2, 79, color="#e0eee9")
    b.text(37, 77.6, "Joint target", color=TEAL)
    b.plot([x3, 100], [y3, y7], ls="--", lw=1.1, color=GRAY, label="Blind mixture")
    for x, y, tag, color, marker, offset in [
        (x3, y3, "3B", TEAL, "s", (4, -3)),
        (100, y7, "7B", BLUE, "o", (-17, 5)),
        (xg, yg, "Gateway", ORANGE, "D", (-23, 7)),
    ]:
        b.plot(x, y, marker, color=color, ms=5)
        b.annotate(tag, (x, y), xytext=offset, textcoords="offset points")
    b.legend(frameon=False, loc="lower right", handlelength=1.8, borderpad=0)
    b.set(
        xlim=(35, 105),
        ylim=(65, 79),
        xticks=[40, 60, 80, 100],
        ylabel="Accuracy (%)",
        xlabel="Mean weighted cost (% of direct 7B)",
    )
    panel(b, "b")
    save(fig, "budget-and-frontier")


def allocation():
    fig, ax = plt.subplots(figsize=(3.25, 1.95), layout="constrained")
    ax.axvline(0, c=GRAY, ls=":", lw=0.85)
    for split, offset, color, marker in [("dev", 0.12, TEAL, "s"), ("test", -0.12, ORANGE, "D")]:
        for y, key in [(2, "gain_to_7b_pp"), (1, "gain_to_3b_pp"), (0, "gain_difference_pp")]:
            r = G[split + "_allocation"][key]
            interval(ax, y + offset, r["mean"], r["ci95"], color, marker)
        ax.plot([], [], marker, ms=4, color=color, label={"dev": "Development", "test": "Test"}[split])
    ax.set(
        yticks=[0, 1, 2],
        yticklabels=["Difference", "Kept on 3B", "Sent to 7B"],
        ylim=(-0.4, 2.65),
        xlabel="Direct 7B − direct 3B (accuracy points)",
        xticks=[-4, 0, 4, 8, 12, 16],
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.42, 1.18),
        frameon=False,
        ncol=2,
        handletextpad=0.2,
        columnspacing=0.6,
    )
    fig.savefig(HERE / "routing-gain.png", dpi=200, facecolor="white")
    save(fig, "routing-gain")


def prefixes():
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(6.75, 2.25),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.10},
    )
    rs = [r for r in DATA["e3_curves"] if not r["small_correct"]]
    for key, color, m, ls in [
        ("restart", BLUE, "o", "--"),
        ("draft", TEAL, "s", "-."),
        ("continue", ORANGE, "D", "-"),
    ]:
        a.plot(
            range(3), [r[key] for r in rs], color=color, marker=m, ls=ls, lw=1.2, ms=4, label=key.capitalize()
        )
    a.set(
        xticks=range(3),
        xticklabels=["128", "256", "512"],
        xlabel="Nominal 1.5B prefix cut (tokens)",
        ylabel="7B accuracy (%)",
        ylim=(21, 61),
    )
    a.legend(loc="lower left", frameon=False, handlelength=1.3, borderpad=0)
    panel(a, "a")
    o = DATA["shared_prefixes"]
    b.axvline(0, color=GRAY, ls=":", lw=0.85)
    for y, key, color, m in [
        (2, "e3_restart_minus_continue_pp", BLUE, "o"),
        (1, "gateway_restart_minus_continue_pp", TEAL, "s"),
        (0, "gateway_minus_e3_effect_pp", ORANGE, "D"),
    ]:
        interval(b, y, o[key]["mean"], o[key]["ci95"], color, m)
    b.set(
        yticks=[0, 1, 2],
        yticklabels=["Difference", "3B prefix", "1.5B prefix"],
        ylim=(-0.5, 2.5),
        xticks=[-15, -5, 5, 15],
        xlabel="Restart − continue (accuracy points)",
    )
    panel(b, "b")
    save(fig, "prefix-transfer")


def learned_policies():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.25), layout="constrained", gridspec_kw={"wspace": 0.14})
    for ax in (a, b):
        ax.axvline(0, c=GRAY, ls=":", lw=0.85)
    study = DATA["cooperation"]
    marks = [
        ("S3 − threshold", "e1_tests", "H3"),
        ("S3 − at-start", "e1_tests", "H2"),
        ("Small probe − solo", "probe_tests", "outcome1_hidden_minus_never"),
        ("Cascade − solo", "partner_tests", "P1_cascade_minus_never"),
    ]
    for y, (label, group, key) in enumerate(marks[::-1]):
        r = study[group][key]
        point, bounds = (
            (r["diff_x100"], r["ci_x100"]) if group == "e1_tests" else (r["mean"], [r["lo"], r["hi"]])
        )
        interval(a, y, point, bounds)
    a.set(
        yticks=range(4),
        yticklabels=[v[0] for v in marks[::-1]],
        ylim=(-0.6, 3.6),
        xticks=[-2, 0, 2, 4],
        xlabel="Reward difference (×100)",
    )
    panel(a, "a")
    rs = sorted(DATA["handoff_seeds"], key=lambda r: r["seed"])
    names = ["Four-run mean"]
    for j, r in enumerate(rs, 1):
        interval(b, 5 - j, float(r["excess"]), ast.literal_eval(r["excess_ci95"]), GRAY, "o")
        names.append(r["seed"].split()[0])
    avg = DATA["across_seeds_pp"]["all"]
    interval(b, 0, avg["mean"], avg["ci95"], ORANGE, "D")
    b.axhline(0.5, c="#bbbbbb", lw=0.65)
    b.set(
        yticks=range(5),
        yticklabels=[names[0]] + names[:0:-1],
        ylim=(-0.55, 4.6),
        xticks=[-2, 0, 2, 4],
        xlabel="Gain over same-rate random (points)",
    )
    panel(b, "b")
    save(fig, "learning-and-controls")


def selection_and_replication():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.45), layout="constrained", gridspec_kw={"wspace": 0.15})
    points = G["dev_points"]
    ref = next(p for p in points if p["family"] == "A" and p["rule"] == "second")

    def coords(p):
        return 100 * p["mean_cost"] / ref["mean_cost"], 100 * p["accuracy"]

    a.axvline(80, color=GRAY, ls=":", lw=0.8)
    a.axhline(100 * ref["accuracy"] - 2, color=GRAY, ls=":", lw=0.8)
    for family, label, color, shape in [
        ("A", "Question", BLUE, "o"),
        ("B", "Prefix", TEAL, "s"),
        ("masked", "Masked", GRAY, "^"),
    ]:
        xs, ys = zip(*sorted({coords(p) for p in points if p["family"] == family}))
        a.scatter(xs, ys, marker=shape, s=10, color=color, label=label)
    a.plot(*coords(G["selected"]), "*", color=ORANGE, ms=9, label="Frozen", zorder=4)
    a.set(
        xlabel="Mean weighted cost (% of direct 7B)",
        ylabel="Development accuracy (%)",
        xticks=[40, 60, 80, 100],
        ylim=(72.5, 81),
    )
    a.legend(frameon=False, ncol=2, handlelength=1, loc="upper left", columnspacing=0.5, borderpad=0)
    panel(a, "a")
    b.axvline(-2, color=GRAY, ls=":", lw=0.9)
    for j, r in enumerate(G["by_launch"], 1):
        b.plot(100 * r["accuracy_gap"], j, "o", ms=4, color=BLUE)
    pooled = G["confirmed"]["accuracy_gap"]
    interval(b, 0, 100 * pooled["mean"], [100 * x for x in pooled["ci95"]], ORANGE, "D")
    b.set(
        yticks=range(6),
        yticklabels=["Pooled"] + [str(j) for j in range(1, 6)],
        xlabel="Gateway − 7B (accuracy points)",
        ylabel="Test launch",
        ylim=(-0.5, 5.5),
        xticks=[-6, -5, -4, -3, -2],
    )
    panel(b, "b")
    save(fig, "selection-and-replication")


if __name__ == "__main__":
    operating_points()
    allocation()
    prefixes()
    learned_policies()
    selection_and_replication()
