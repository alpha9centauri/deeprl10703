#!/usr/bin/env bash
# Merge final2 LoRA checkpoints to standalone weights as they appear.
#
# Runs on CPU only, so it can work through the backlog while both GPUs are
# still training. vLLM 0.19.1's LoRA path OOMs on this card, so every
# checkpoint has to be merged before it can be evaluated; doing it here means
# the GPU evaluation queue never waits on a CPU merge.
set -u
ROOT=/data_new/vchandr2/handoff-rl
PY=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
DEADLINE=$(( $(date +%s) + 6*3600 ))

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    pending=0
    for run in final2-lam0.1 final2-lam0.3 final2-lam1.0; do
        for src in "$ROOT/runs/main1/$run"/ckpt-* "$ROOT/runs/main1/$run/adapter"; do
            [ -f "$src/adapter_model.safetensors" ] || { pending=1; continue; }
            tag=$(basename "$src")
            out="$ROOT/runs/main1/$run/merged-$tag"
            [ -f "$out/model.safetensors" ] && continue
            echo "$(date '+%H:%M:%S') merging $run/$tag"
            "$PY" "$ROOT/scripts/main1_merge.py" --adapter "$src" --out "$out" \
                || echo "  FAILED $run/$tag"
        done
    done
    # exit once every run that has a final adapter has had it merged and no
    # training process is left to produce more. STOP lets me end it by hand.
    [ -f "$ROOT/runs/main1/final2.MERGE_STOP" ] && { echo "stop file"; break; }
    if ! pgrep -u "$USER" -f "scripts/final2_grpo.py" >/dev/null 2>&1 \
       && [ "$pending" -eq 0 ]; then
        echo "all checkpoints merged and no training running"; break
    fi
    sleep 120
done
