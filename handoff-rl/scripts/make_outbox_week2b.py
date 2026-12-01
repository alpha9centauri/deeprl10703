"""Week 2b delivery folder."""
import shutil, sys
from datetime import date
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PLOTS, ROOT, TABLES

CSVS = ["w2b_budget_readout", "w2b_router3_operating_points", "w2b_agreement_auc",
        "w2b_agreement_stats", "w2b_router3_curves", "w2b_grpo_summary",
        "w2b_awq_memory", "w2b_predictions_vs_actual"]
PNGS = ["w2b_cost_accuracy_gsm8k.png", "w2b_cost_accuracy_math500.png",
        "w2b_grpo_reward.png"]
WHAT = {
 "w2b_budget_readout.csv": "Part A. Best accuracy at or under 40/60/80/100% of big alone's mean cost (c_b=5), per dataset, no interpolation, 'none' where nothing fits. Swept rows pick the threshold or lambda with hindsight; the Router 2 cross-fitted row picks it under the budget on one half and applies it to the other, with its realised cost on the row below.",
 "w2b_router3_operating_points.csv": "Part B. Cross-fitted operating points for Router 3a/3b at k=2,3,4 and Router 2+, at c_b = 3, 5 and 10, with how often each option was chosen.",
 "w2b_agreement_auc.csv": "Part B. AUC of the k-sample agreement score for predicting that the Week 1 greedy small answer is right.",
 "w2b_agreement_stats.csv": "Mean agreement and mean sample tokens per k, which set Router 3's floor cost.",
 "w2b_router3_curves.csv": "The full Router 3 / Router 2+ sweeps behind the plots and the budget table.",
 "w2b_grpo_summary.csv": "Part C. The GRPO settings that fit, seconds per step (HF generate and vLLM colocate), peak memory, reward and KL at steps 1/10/25/50, eval accuracy before and after, and 500-step estimates.",
 "w2b_awq_memory.csv": "Part C7. AWQ 4-bit 7B vs Week 1 bf16 7B on the 200 eval ids, peak GPU memory, and the training peaks it would have to share the card with.",
 "w2b_predictions_vs_actual.csv": "PREREG_week2b.md predictions beside the measured numbers.",
 "w2b_cost_accuracy_gsm8k.png": "GSM8K: small alone, big alone, ceiling, Router 2, Router 2+, Router 3a at k=2 and k=4, with operating points marked.",
 "w2b_cost_accuracy_math500.png": "MATH-500: same axes.",
 "w2b_grpo_reward.png": "GRPO smoke test: mean reward per step and KL to the reference, 50 steps.",
 "PREREG_week2b.md": "The Week 2 part 2 pre-registration, committed before any GPU run in this part.",
}

def main():
    out = Path.home() / "outbox" / f"{date.today().isoformat()}_handoff-week2b"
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
    shutil.copy2(ROOT / "PREREG_week2b.md", out / "PREREG_week2b.md")
    copied.append("PREREG_week2b.md")
    lines = [
        "# handoff-rl, Week 2 part 2 - what each file is", "",
        "Part A: the fixed-budget readout, now the main comparison format.",
        "Part B: Router 3 (agreement across extra small-model samples) and Router 2+.",
        "Part C: a GRPO smoke test of the 1.5B on GPU 1, plus a 4-bit 7B memory check.",
        "",
        "Cost: cost = small_tokens x 1 + big_tokens x c_b, c_b = 5 unless stated. Every",
        "small token counts, including the extra samples Router 3 and Router 2+ draw,",
        "whether or not the question is then sent on. That is why Router 3's floor cost",
        "sits above several of the budgets and its rows read 'none'.",
        "",
        "'Big alone' is the Week 1 system, which never runs the small model. Week 1",
        "handoff points are charged only the prefix, so they are not comparable on cost",
        "with the router curves, which pay for the whole small answer.",
        "",
        "Cross-fitting uses split seed 20261104; sampling seed 20261104; GRPO train",
        "subset seed 20261104 and eval subset seed 20261105.", "",
    ]
    for n in copied:
        lines.append(f"- **{n}** - {WHAT.get(n, 'see PREREG_week2b.md')}")
    lines += ["", "Not included: raw generations, per-token log-probs, features and the",
              "LoRA adapters. They stay under /data_new/vchandr2/handoff-rl/ in",
              "results/ and runs/grpo-smoke/."]
    (out / "NOTE.md").write_text("\n".join(lines) + "\n")
    print(f"outbox: {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size} bytes)")

if __name__ == "__main__":
    main()
