"""Week 2 step 9: assemble ~/outbox/<today>_handoff-week2-routers/."""
import shutil
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, ROOT, TABLES

CSVS = ["w2_ceiling_choice_counts", "w2_small_wrong_rescue", "w2_logprob_alignment",
        "w2_run_noise", "w2_operating_points", "w2_router_curves", "w2_router2_auc",
        "w2_success", "w2_predictions_vs_actual"]
PNGS = ["w2_cost_accuracy_gsm8k.png", "w2_cost_accuracy_math500.png"]

WHAT = {
 "w2_ceiling_choice_counts.csv": "Step 1, first table. How often the Week 1 best-case ceiling picks each option at c_b = 5, per dataset, including 'nothing correct'.",
 "w2_small_wrong_rescue.csv": "Step 1, second table. Of the questions the small model's full answer got wrong: which cut rescued them (25/50/75% only, more than one, none), and how many big alone got right. The first five categories partition the small-wrong set; the big-alone row is reported alongside and overlaps them.",
 "w2_logprob_alignment.csv": "The amended consistency check: re-tokenised token-count match against the Week 1 recorded counts (the gate, 99%), exact token-id match, and the share of Week 1 output tokens whose scored log-prob is the highest-probability token at that position (reported, not a gate).",
 "w2_run_noise.csv": "Run-to-run noise: Week 1 small-model accuracy vs the step 3 rerun, the difference, and per-question correctness agreement. The yardstick for whether a router's margin against big alone is meaningful.",
 "w2_operating_points.csv": "Chosen operating point per router per dataset at c_b = 3, 5 and 10: accuracy, mean cost, cost as a percentage of big alone, accuracy minus big alone, and how often each option was chosen. Includes small-alone and big-alone reference rows. Both Router 1 scores are present: the boxed log-prob (the pre-registered main score) and the mean log-prob.",
 "w2_router_curves.csv": "The full accuracy-vs-cost sweep behind the plots: threshold percentile for Router 1 (0 to 100 in steps of 5), lambda for Router 2 (20 log-spaced values from 0.001 to 10), at each c_b.",
 "w2_router2_auc.csv": "AUC of Router 2's 'small alone is right' classifier on held-out halves, plus the split seed.",
 "w2_success.csv": "Pass or fail against the pre-registered criterion per dataset, with the two bars, the best router, and whether its margin against big alone exceeds run-to-run noise.",
 "w2_predictions_vs_actual.csv": "The PREREG_week2.md predictions beside the measured numbers, with the difference.",
 "w2_cost_accuracy_gsm8k.png": "GSM8K: Week 1 points and ceiling in grey, plus the three router curves with their operating points marked (diamonds). Note the cost-accounting difference stated on the figure.",
 "w2_cost_accuracy_math500.png": "MATH-500: same axes as the GSM8K plot.",
 "PREREG_week2.md": "The Week 2 pre-registration, committed before any GPU run, with the dated amendment that replaced the identical-text gate. Original predictions and success criterion unedited.",
}


def main():
    out = Path.home() / "outbox" / f"{date.today().isoformat()}_handoff-week2-routers"
    out.mkdir(parents=True, exist_ok=True)
    copied = []
    for n in CSVS:
        f = TABLES / f"{n}.csv"
        if f.exists():
            shutil.copy2(f, out / f.name); copied.append(f.name)
    for n in PNGS:
        f = PLOTS / n
        if f.exists():
            shutil.copy2(f, out / f.name); copied.append(f.name)
    shutil.copy2(ROOT / "PREREG_week2.md", out / "PREREG_week2.md")
    copied.append("PREREG_week2.md")

    lines = [
        "# handoff-rl, Week 2 part 1 - what each file is",
        "",
        "Two router baselines that decide AFTER the small model has finished its answer,",
        "using only features of that answer, plus a breakdown of the Week 1 ceiling.",
        "Qwen2.5-1.5B-Instruct (small) and Qwen2.5-7B-Instruct (big) on GSM8K test (1319)",
        "and MATH-500 (500). No training.",
        "",
        "Cost: cost = small_tokens x 1 + big_tokens x c_b, c_b = 5 unless stated.",
        "Because both routers run the small model to completion before deciding, every",
        "router option is charged the full small token count - handoffs included. The",
        "Week 1 handoff points were charged only the prefix, so the Week 1 points and the",
        "router curves on the plots are not directly comparable on cost. 'Big alone' as the",
        "comparison baseline is the Week 1 system, which never runs the small model.",
        "",
        "Every router decision is cross-fitted on two halves (split seed 20261104): a rule",
        "tuned on one half is applied only to the other, so no question is decided by a",
        "rule that saw it.",
        "",
    ]
    for n in copied:
        lines.append(f"- **{n}** - {WHAT.get(n, 'see PREREG_week2.md')}")
    lines += [
        "",
        "Not included here: raw generations, per-token log-probs and the feature CSVs.",
        "They stay in /data_new/vchandr2/handoff-rl/results/ (raw/, scored/, features/).",
    ]
    (out / "NOTE.md").write_text("\n".join(lines) + "\n")
    print(f"outbox: {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
