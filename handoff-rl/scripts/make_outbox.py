"""Step 11: assemble ~/outbox/<today>_handoff-week1/ for the handoff upload."""
import shutil
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, ROOT, TABLES

CSVS = ["baselines", "handoff", "ceiling", "strategy_points", "math500_by_level",
        "predictions_vs_actual"]

WHAT = {
    "baselines.csv": "Table (a). Each model alone on each dataset: accuracy and mean generated tokens.",
    "handoff.csv": "Table (b). Per dataset and cut: accuracy, mean small tokens before the cut, mean big tokens generated, mean total cost at c_b=5, and accuracy split by whether the small model's full answer was right. cut_rule_counts says how many prefixes ended at a line break vs the whitespace fallback.",
    "ceiling.csv": "Table (c). Best-case ceiling per dataset at c_b = 3, 5, 10, beside big-alone accuracy and cost. chosen_counts says which option the oracle picked.",
    "strategy_points.csv": "The points plotted in cost_accuracy_*.png: accuracy and mean cost (c_b=5) for every strategy plus the ceiling.",
    "math500_by_level.csv": "Accuracy by MATH-500 difficulty level 1-5 for small alone, big alone and handoff at 50%. Also the table view for the by-level plot.",
    "predictions_vs_actual.csv": "Table (d). The PREREG.md predictions beside the measured numbers, with the difference.",
    "cost_accuracy_gsm8k.png": "GSM8K: accuracy vs mean cost (c_b=5), one point per strategy plus the best-case ceiling.",
    "cost_accuracy_math500.png": "MATH-500: same axes as the GSM8K plot.",
    "accuracy_by_math500_level.png": "Accuracy by MATH-500 difficulty level, three series: small alone, big alone, handoff at 50%.",
    "PREREG.md": "The pre-registration, committed before any GPU run: what was measured, the success criteria, the published reference numbers and their source, and the predicted numbers.",
}


def main():
    out = Path.home() / "outbox" / f"{date.today().isoformat()}_handoff-week1"
    out.mkdir(parents=True, exist_ok=True)
    copied = []
    for n in CSVS:
        f = TABLES / f"{n}.csv"
        if f.exists():
            shutil.copy2(f, out / f.name)
            copied.append(f.name)
    for f in sorted(PLOTS.glob("*.png")):
        shutil.copy2(f, out / f.name)
        copied.append(f.name)
    shutil.copy2(ROOT / "PREREG.md", out / "PREREG.md")
    copied.append("PREREG.md")

    lines = [
        "# handoff-rl, Week 1 - what each file is",
        "",
        "Measurement only: no training. Qwen2.5-1.5B-Instruct (small) and",
        "Qwen2.5-7B-Instruct (big) on GSM8K test (1319 questions) and MATH-500 (500).",
        "Greedy decoding, max_tokens 2048, max_model_len 4096, scored with math-verify.",
        "",
        "Cost model: cost = small_tokens x 1 + big_tokens x c_b. c_b = 5 unless a file",
        "says otherwise; ceiling.csv also reports c_b = 3 and 10.",
        "",
    ]
    for n in copied:
        lines.append(f"- **{n}** - {WHAT.get(n, 'see PREREG.md')}")
    lines += [
        "",
        "Raw and scored generations are not included here: they are large and stay in",
        "/data_new/vchandr2/handoff-rl/results/ (raw/ then scored/, one JSONL per run).",
    ]
    (out / "NOTE.md").write_text("\n".join(lines) + "\n")
    print(f"outbox: {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
