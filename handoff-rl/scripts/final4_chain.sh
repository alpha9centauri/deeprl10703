#!/usr/bin/env bash
# final4: lambda 0.1 and 1.0 trained in sequence on GPU 0, then every checkpoint
# of all three arms evaluated on DEV. lambda 0.3 is final3 run D, reused.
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

train () {   # train <lam> <run>
    local lam="$1" run="$2" name="final4-$2"
    [ -f "$ROOT/audit/logs/$name.log" ] && { echo "$(date '+%H:%M:%S') $name already ran"; return 0; }
    wait_gpu0
    echo "$(date '+%H:%M:%S') launching $run (lambda=$lam)"
    HANDOFF_GPU=0 HANDOFF_PY="$PYT" bash "$ROOT/scripts/gpu_run.sh" "$name" 100 \
        "$ROOT/scripts/final3_grpo.py" \
        --adapter "$ROOT/runs/main1/final1-rimmediate/adapter" \
        --lam "$lam" --c-big 2210.64 --steps 100 --ckpt-every 25 \
        --lr 2e-4 --beta 0.04 --eps-start 0 --micro-batch 1 \
        --temperature 0.9 --max-completion-length 2048 --run-name "$run" || return 1
    sleep 90
    "$PYA" "$ROOT/scripts/final3_watch_collapse.py" --run-name "$run" \
        --runlog "audit/$name.runlog" > "$ROOT/audit/$name-watch.log" 2>&1 &
    local w=$!
    echo "$(date '+%H:%M:%S') collapse watchdog PID=$w -> audit/$name-watch.log"
    while pgrep -u "$USER" -f "scripts/final3_grpo.py" >/dev/null 2>&1; do sleep 60; done
    kill "$w" 2>/dev/null
    echo "$(date '+%H:%M:%S') $run done; checkpoints: $(ls -d runs/main1/$run/ckpt-* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
    [ -f "runs/main1/$run/collapse.json" ] && cat "runs/main1/$run/collapse.json"
}

train 0.1 final4-lam0.1
train 1.0 final4-lam1.0

# DEV evaluation: every checkpoint of the two new arms (lambda 0.3 = run D is
# already evaluated). Newest first, because a collapsed run's late checkpoints
# are the useless ones and I would rather spend the card on the live ones.
for run in final4-lam0.1 final4-lam1.0; do
    for step in $(ls -d runs/main1/$run/ckpt-* 2>/dev/null | sed 's/.*ckpt-//' | sort -rn); do
        src="runs/main1/$run/ckpt-$step"; out="runs/main1/$run/merged-ckpt-$step"
        [ -f "$src/adapter_model.safetensors" ] || continue
        [ -f "$ROOT/runs/main1/eval_${run}-ckpt${step}_math.jsonl" ] && continue
        [ -f "$out/model.safetensors" ] || "$PYT" "$ROOT/scripts/main1_merge.py" \
            --adapter "$ROOT/$src" --out "$ROOT/$out" >/dev/null 2>&1
        name="final4-eval-${run#final4-}-$step"; wait_gpu0
        HANDOFF_GPU=0 bash "$ROOT/scripts/gpu_run.sh" "$name" 2000 \
            "$ROOT/scripts/final2_eval.py" --model-path "$ROOT/$out" \
            --run-name "${run}-ckpt${step}" || continue
        while ! grep -q WRAPPER_EXIT "$ROOT/audit/logs/$name.log" 2>/dev/null; do sleep 30; done
        echo "$(date '+%H:%M:%S') $name -> $(grep -h '\[ALERT\]' "$ROOT/audit/$name.runlog" 2>/dev/null | tail -1)"
    done
done
echo "$(date '+%H:%M:%S') final4 training and DEV evaluation done"
