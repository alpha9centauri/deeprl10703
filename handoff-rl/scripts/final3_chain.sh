#!/usr/bin/env bash
# final3 on one GPU: run A, then run B, then evaluate all four checkpoints.
#
# GPU 1 belongs to another job this evening, so the two runs are sequential on
# GPU 0 rather than parallel. Paths are absolute throughout: run_with_alert.py
# chdirs into audit/ before launching its child.
set -u
ROOT=/data_new/vchandr2/handoff-rl
PYT=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
cd "$ROOT"

wait_for_gpu0 () {
    # gpu_run.sh refuses outright when the card is busy and returns non-zero;
    # without this the whole chain fell through in two seconds because a smoke
    # test was still finishing.
    local waited=0
    while [ "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do
        waited=$((waited + 1))
        [ "$waited" -gt 240 ] && { echo "GPU 0 still busy after 2h"; return 1; }
        sleep 30
    done
    for _ in $(seq 1 60); do
        [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
        sleep 5
    done
}

launch () {   # launch <wrapper name> <run-name> <lr> <beta>
    local name="$1" run="$2" lr="$3" beta="$4" log
    wait_for_gpu0 || return 1
    echo "$(date '+%H:%M:%S') launching $run (lr=$lr beta=$beta)"
    HANDOFF_GPU=0 HANDOFF_PY="$PYT" bash "$ROOT/scripts/gpu_run.sh" "$name" 200 \
        "$ROOT/scripts/final3_grpo.py" \
        --adapter "$ROOT/runs/main1/final1-rimmediate/adapter" \
        --lam 1.0 --c-big 2210.64 --steps 200 --ckpt-every 100 \
        --lr "$lr" --beta "$beta" --eps-start 0 --run-name "$run" || return 1
    log="$ROOT/audit/logs/$name.log"
    # gpu_run.sh returns 0 once it has dispatched into tmux, so a job that dies
    # a second later still looks launched; wait for the wrapper's real exit.
    while ! grep -q WRAPPER_EXIT "$log" 2>/dev/null; do sleep 60; done
    echo "$(date '+%H:%M:%S') $run -> $(grep WRAPPER_EXIT "$log" | tail -1)"
    while pgrep -u "$USER" -f "scripts/final3_grpo.py" >/dev/null 2>&1; do sleep 20; done
    for _ in $(seq 1 60); do
        [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
        sleep 5
    done
}

launch final3-runA final3-runA 2e-4 0.04 || { echo "run A failed to start"; exit 1; }
launch final3-runB final3-runB 2e-4 0    || { echo "run B failed to start"; exit 1; }

# merge every checkpoint (CPU) then evaluate it on GPU 0
for run in final3-runA final3-runB; do
    for step in 100 200; do
        src="$ROOT/runs/main1/$run/ckpt-$step"
        out="$ROOT/runs/main1/$run/merged-ckpt-$step"
        [ -f "$src/adapter_model.safetensors" ] || { echo "missing $src"; continue; }
        [ -f "$out/model.safetensors" ] || "$PYT" "$ROOT/scripts/main1_merge.py" \
            --adapter "$src" --out "$out" >/dev/null 2>&1
        rn="$run-ckpt$step"
        [ -f "$ROOT/runs/main1/eval_${rn}_math.jsonl" ] && continue
        name="final3-eval-${run#final3-}-$step"
        wait_for_gpu0 || continue
        HANDOFF_GPU=0 bash "$ROOT/scripts/gpu_run.sh" "$name" 2000 \
            "$ROOT/scripts/final2_eval.py" --model-path "$out" --run-name "$rn" \
            || continue
        while ! grep -q WRAPPER_EXIT "$ROOT/audit/logs/$name.log" 2>/dev/null; do sleep 30; done
        echo "$(date '+%H:%M:%S') $name -> $(grep WRAPPER_EXIT "$ROOT/audit/logs/$name.log" | tail -1)"
        for _ in $(seq 1 60); do
            [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
            sleep 5
        done
    done
done
echo "$(date '+%H:%M:%S') final3 chain done"
