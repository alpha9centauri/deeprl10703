#!/usr/bin/env bash
# final4 step 5: select one checkpoint per lambda on DEV, then read TEST once.
# The selection is computed by script from the DEV evals, not chosen by hand.
set -u
ROOT=/data_new/vchandr2/handoff-rl
PYT=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
PYA=/data_new/vchandr2/miniconda3/envs/handoff-rl/bin/python
cd "$ROOT"

wait_gpu0 () {
    while [ "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do sleep 20; done
    for _ in $(seq 1 60); do
        [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
        sleep 5
    done
}

echo "$(date '+%H:%M:%S') waiting for the lambda=0.3 DEV evaluations"
while ! grep -q "final4 lambda=0.3 done" audit/final4-lam03.log 2>/dev/null; do sleep 60; done

"$PYA" "$ROOT/scripts/final4_select.py" || exit 1
mapfile -t PICKS < <("$PYA" -c "
import json;print('\n'.join(f\"{r['run']} {r['step']}\" for r in json.load(open('runs/main1/final4_selected.json'))))")
echo "$(date '+%H:%M:%S') selected: ${PICKS[*]}"

for p in "${PICKS[@]}"; do
    run=${p% *}; step=${p#* }
    out="runs/main1/$run/merged-ckpt-$step"
    [ -f "$out/model.safetensors" ] || "$PYT" "$ROOT/scripts/main1_merge.py" \
        --adapter "$ROOT/runs/main1/$run/ckpt-$step" --out "$ROOT/$out" >/dev/null 2>&1
    rn="${run}-ckpt${step}"
    [ -f "$ROOT/runs/main1/test_${rn}_math.jsonl" ] && { echo "already on TEST: $rn"; continue; }
    name="final4-test-${run#final4-}-$step"; wait_gpu0
    HANDOFF_GPU=0 bash "$ROOT/scripts/gpu_run.sh" "$name" 7973 \
        "$ROOT/scripts/test_eval.py" --model-path "$ROOT/$out" --run-name "$rn" || continue
    while ! grep -q WRAPPER_EXIT "$ROOT/audit/logs/$name.log" 2>/dev/null; do sleep 30; done
    echo "$(date '+%H:%M:%S') $name -> $(grep -h '\[ALERT\]' "$ROOT/audit/$name.runlog" 2>/dev/null | tail -1)"
done
echo "$(date '+%H:%M:%S') final4 TEST done"
