"""Week 2b: GRPO summary table and predictions vs actual."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SCORED, TABLES, read_jsonl

OUT = ROOT / "runs" / "grpo-smoke"


def main():
    cfg = json.load(open(OUT / "run_config_grpo-smoke.json"))
    hist = json.load(open(OUT / "log_history_grpo-smoke.json"))
    vcfg = json.load(open(OUT / "run_config_grpo-vllm-colocate.json"))
    mem = json.load(open(OUT / "awq7b-eval200_memory.json"))
    before = json.load(open(OUT / "eval_untrained_scored.json"))
    after = json.load(open(OUT / "eval_trained_scored.json"))
    ids = json.load(open(OUT / "subsets.json"))["eval_ids"]
    w1s = {x["id"]: x for x in read_jsonl(SCORED / "small-gsm8k.jsonl")}
    w1b = {x["id"]: x for x in read_jsonl(SCORED / "big-gsm8k.jsonl")}
    awq = {x["id"]: x for x in read_jsonl(SCORED / "awq7b-eval200.jsonl")}

    def pick(step, key):
        m = [h for h in hist if h.get("step") == step and "reward" in h]
        return round(m[0].get(key, 0.0), 6) if m else None

    rows = [{
        "setting_that_fit": f"{cfg['prompts_per_step']} prompts x "
                            f"{cfg['num_generations']} generations "
                            f"(micro-batch {cfg['per_device_train_batch_size']}, "
                            f"grad accum {cfg['gradient_accumulation_steps']})",
        "oom_fallbacks_needed": 0,
        "seconds_per_step_hf": round(cfg["seconds_per_step"], 2),
        "total_minutes_50_steps": round(cfg["wall_seconds"] / 60, 1),
        "peak_allocated_gib": round(cfg["peak_allocated_gib"], 2),
        "peak_reserved_gib": round(cfg["peak_reserved_gib"], 2),
        "reward_step1": pick(1, "reward"), "reward_step10": pick(10, "reward"),
        "reward_step25": pick(25, "reward"), "reward_step50": pick(50, "reward"),
        "kl_step1": pick(1, "kl"), "kl_step10": pick(10, "kl"),
        "kl_step25": pick(25, "kl"), "kl_step50": pick(50, "kl"),
        "eval_before_pct": round(100 * sum(r["correct"] for r in before) / len(before), 2),
        "eval_after_pct": round(100 * sum(r["correct"] for r in after) / len(after), 2),
        "week1_vllm_same_ids_pct": round(100 * sum(w1s[i]["correct"] for i in ids) / len(ids), 2),
        "seconds_per_step_vllm_colocate": round(vcfg["seconds_per_step"], 2),
        "vllm_colocate_peak_reserved_gib": round(vcfg["peak_reserved_gib"], 2),
        "est_500_steps_hours_hf": round(cfg["seconds_per_step"] * 500 / 3600, 2),
        "est_500_steps_hours_vllm": round(vcfg["seconds_per_step"] * 500 / 3600, 2),
    }]
    pd.DataFrame(rows).to_csv(TABLES / "w2b_grpo_summary.csv", index=False)

    awq_rows = [{
        "n": len(ids),
        "bf16_7b_accuracy_pct": round(100 * sum(w1b[i]["correct"] for i in ids) / len(ids), 2),
        "awq_4bit_7b_accuracy_pct": round(100 * sum(awq[i]["correct"] for i in ids) / len(ids), 2),
        "gpu_memory_utilization": mem["gpu_mem_util"],
        "awq_peak_mib": mem["peak_mib"],
        "awq_peak_gib": round(mem["peak_mib"] / 1024, 2),
        "grpo_train_peak_gib_hf": round(cfg["peak_reserved_gib"], 2),
        "grpo_train_peak_gib_vllm_colocate": round(vcfg["peak_reserved_gib"], 2),
        "card_total_gib": 23.68,
        "awq_plus_hf_training_gib": round(mem["peak_mib"] / 1024 + cfg["peak_reserved_gib"], 2),
    }]
    pd.DataFrame(awq_rows).to_csv(TABLES / "w2b_awq_memory.csv", index=False)

    preds = json.loads((ROOT / "prereg_week2b_predictions.json").read_text())
    auc = pd.read_csv(TABLES / "w2b_agreement_auc.csv")
    actual = {
        "grpo_seconds_per_step": round(cfg["seconds_per_step"], 2),
        "grpo_peak_gib": round(cfg["peak_reserved_gib"], 2),
        "grpo_reward_step1": pick(1, "reward"), "grpo_reward_step50": pick(50, "reward"),
        "grpo_kl_step50": pick(50, "kl"),
        "grpo_eval_before": rows[0]["eval_before_pct"],
        "grpo_eval_after": rows[0]["eval_after_pct"],
        "c3_difference": round(rows[0]["eval_before_pct"] - rows[0]["week1_vllm_same_ids_pct"], 2),
        "awq_accuracy": awq_rows[0]["awq_4bit_7b_accuracy_pct"],
        "bf16_accuracy": awq_rows[0]["bf16_7b_accuracy_pct"],
        "awq_peak_gib": awq_rows[0]["awq_peak_gib"],
        "est_500_steps_hours": rows[0]["est_500_steps_hours_hf"],
    }
    for _, r in auc.iterrows():
        k = r["score"].split("=")[1]
        actual[f"auc_agreement_k{k}_{r['dataset']}"] = r["auc_greedy_small_is_right"]
    pv = [{"quantity": q, "predicted": p, "actual": actual.get(q),
           "difference": (None if actual.get(q) is None else round(actual[q] - p, 4))}
          for q, p in preds.items()]
    pd.DataFrame(pv).to_csv(TABLES / "w2b_predictions_vs_actual.csv", index=False)
    for f in ("w2b_grpo_summary", "w2b_awq_memory", "w2b_predictions_vs_actual"):
        print(f"wrote {TABLES/f}.csv")
    print()
    print(pd.DataFrame(rows).T.to_string())
    print()
    print(pd.DataFrame(awq_rows).T.to_string())
    print()
    print(pd.DataFrame(pv).to_string(index=False))


if __name__ == "__main__":
    main()
