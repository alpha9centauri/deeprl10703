"""Merge a LoRA adapter into standalone weights.

vLLM 0.19.1's LoRA path OOMs inside a compiled graph call on this card even with
the GPU idle, while the same model runs fine without LoRA. Merging sidesteps the
LoRA machinery entirely and is faster at inference too. Done on CPU so it cannot
contend with anything on either GPU.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import SMALL_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    base = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, dtype=torch.bfloat16,
                                                device_map="cpu")
    m = PeftModel.from_pretrained(base, args.adapter, device_map="cpu")
    m = m.merge_and_unload()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    m.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print(f"[DONE] merged {args.adapter} -> {args.out}")


if __name__ == "__main__":
    main()
