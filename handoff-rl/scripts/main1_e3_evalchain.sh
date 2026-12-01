#!/usr/bin/env bash
# Merge each GRPO checkpoint and evaluate it on DEV, one GPU job at a time.
#
# Evaluated at n=1000, not the 500 the plan named: the base, E2 and big-alone
# references already exist at n=1000 under the same seed, and matching them keeps
# every comparison paired on identical questions. 1000 is strictly more data.
set -uo pipefail
ROOT=/data_new/vchandr2/handoff-rl
A=$ROOT/audit
PY=/data_new/vchandr2/miniconda3/envs/handoff-rl/bin/python
PYT=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
for st in 50 100 150 200; do
    CK=$ROOT/runs/main1/e3-grpo/ckpt-$st
    MG=$ROOT/runs/main1/e3-grpo/merged-$st
    [ -d "$CK" ] || { echo "no $CK, skipping"; continue; }
    if [ ! -f "$MG/config.json" ]; then
        echo "=== $(date '+%T') merging ckpt-$st"
        HF_HOME=$ROOT/hf_cache "$PYT" "$ROOT/scripts/main1_merge.py" \
            --adapter "$CK" --out "$MG" >> "$A/logs/main1-e3-merge.log" 2>&1 \
            || { echo "!!! merge $st failed"; exit 1; }
    fi
    for ds in gsm8k math; do
        name="main1-e3eval-$st-$ds"
        [ -f "$ROOT/runs/main1/eval_e3-${st}_${ds}.jsonl" ] && continue
        echo "=== $(date '+%T') eval ckpt-$st $ds"
        rm -f "$A/DONE" "$A/FAILED" "$A/logs/$name.log" "$A/$name.runlog"
        HANDOFF_GPU=1 bash "$ROOT/scripts/gpu_run.sh" "$name" 1000 \
            "$ROOT/scripts/main1_eval.py" --dataset "$ds" --model-path "$MG" \
            --n 1000 --run-name "e3-$st" || { echo "!!! launch $name failed"; exit 1; }
        while [ ! -e "$A/DONE" ] && [ ! -e "$A/FAILED" ]; do sleep 15; done
        [ -e "$A/FAILED" ] && { echo "!!! $name FAILED"; cat "$A/FAILED"; exit 1; }
        echo "    $(grep -h '^\[EVAL' "$A/logs/$name.log" | head -1)"
    done
done
echo "### e3 eval chain complete $(date '+%F %T')"
