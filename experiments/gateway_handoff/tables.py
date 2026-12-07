"""Export the operating points and accounting for each trained system."""
import csv

from data import HERE, load

RESULT = HERE / "results"
NAMES = {"gateway":"Gateway RL", "handoff":"Handoff RL", "combined":"Combined RL",
         "sft":"Continued SFT", "grpo":"Centered GRPO", "warm":"Warm-up SFT",
         "ridge":"Ridge", "a1":"E1 A1", "frozen":"Frozen Laya",
         "handoff_masked":"Handoff (masked)", "combined_masked":"Combined (masked)",
         "hybrid75":"Gateway + native (75%)"}


def tables():
    res = load(RESULT/"estimates.json")
    acc = res["accuracies"]
    strings = []
    for key, source in (("gwacc","gateway"),("hoacc","handoff"),("coacc","combined"),("rndacc","random")):
        strings.append(r"\newcommand{\%s}{%.2f}" % (key, 100*acc[source]["accuracy"]))
    strings.append(r"\newcommand{\budget}{%s}" % f'{res["target"]:,.1f}')
    rows = []
    for arm in ("gateway","handoff","combined","sft","a1"):
        a = res["systems"][arm]
        rows.append(r"%s & %.2f & %.2f & %s \\" % (NAMES[arm], 100*a["matched"]["accuracy"],
                    100*a["deployed"]["accuracy"],f'{a["deployed"]["cost"]:,.1f}'))
    rows.append(r"Random & %.2f & \multicolumn{2}{c}{---} \\" % (100*acc["random"]["accuracy"]))
    strings.append(r"\newcommand{\systemrows}{"+"\n"+"\n".join(rows)+"}")
    (RESULT/"measurements.tex").write_text("\n".join(strings)+"\n")
    headings = ["system","budget_units","accuracy_pct","ci95_low_pct","ci95_high_pct",
                "entry_pct","late_pct","rescue_pct","harm_pct","controller_calls_per_question",
                "deployed_accuracy_pct","deployed_cost_units"]
    with (RESULT/"operating-points.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headings)
        for name, arm in res["systems"].items():
            m, d = arm["matched"], arm["deployed"]
            if name == "hybrid75":
                calls = 1
            elif name.startswith("combined"):
                calls = 1+m["eligible_after_entry"]
            elif name.startswith("handoff"):
                calls = m["eligible_after_entry"]
            else:
                calls = 1
            writer.writerow([name, m["cost"], 100*m["accuracy"], *[100*v for v in acc[name]["ci95"]],
                             100*m["early"], 100*m["late"] if "late" in m else "",
                             100*m["rescue"] if "rescue" in m else "", 100*m["harm"] if "harm" in m else "",
                             calls, 100*d["accuracy"], d["cost"]])


if __name__ == "__main__":
    tables()
