#!/usr/bin/env bash
# final6: three fresh seeds of final4 lambda=0.1, 25 steps each, then TEST.
# Sequential on one GPU; takes whichever of 0/1 is free at each step.
set -u
ROOT=/data_new/vchandr2/handoff-rl
PYT=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
PYA=/data_new/vchandr2/miniconda3/envs/handoff-rl/bin/python
cd "$ROOT"

pick_gpu () {   # echo the index of a free GPU, waiting until one is
    while true; do
        for g in 0 1; do
            n=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | wc -l)
            u=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
            if [ "$n" -eq 0 ] && [ "$u" -le 1500 ]; then echo "$g"; return; fi
        done
        sleep 30
    done
}

train () {   # train <seed>
    local sd="$1" run="final6-seed$1" name="final6-seed$1"
    [ -f "$ROOT/audit/logs/$name.log" ] && { echo "$(date '+%H:%M:%S') $name already ran"; return 0; }
    local g; g=$(pick_gpu)
    echo "$(date '+%H:%M:%S') launching seed $sd on GPU $g"
    HANDOFF_GPU="$g" HANDOFF_PY="$PYT" bash "$ROOT/scripts/gpu_run.sh" "$name" 25 \
        "$ROOT/scripts/final3_grpo.py" \
        --adapter "$ROOT/runs/main1/final1-rimmediate/adapter" \
        --lam 0.1 --c-big 2210.64 --steps 25 --ckpt-every 25 \
        --lr 2e-4 --beta 0.04 --eps-start 0 --micro-batch 1 \
        --temperature 0.9 --max-completion-length 2048 \
        --seed "$sd" --run-name "$run" || return 1
    sleep 90
    "$PYA" "$ROOT/scripts/final3_watch_collapse.py" --run-name "$run" \
        --runlog "audit/$name.runlog" > "$ROOT/audit/$name-watch.log" 2>&1 &
    local w=$!
    while pgrep -u "$USER" -f "scripts/final3_grpo.py" >/dev/null 2>&1; do sleep 45; done
    kill "$w" 2>/dev/null
    echo "$(date '+%H:%M:%S') seed $sd done; checkpoints: $(ls -d runs/main1/$run/ckpt-* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
    [ -f "runs/main1/$run/collapse.json" ] && cat "runs/main1/$run/collapse.json"
}

for sd in 50205 50206 50207; do train "$sd"; done

# TEST on the Week 5 split, restart mode, reusing the 1.5B/7B references
for sd in 50205 50206 50207; do
    run="final6-seed$sd"; src="runs/main1/$run/ckpt-25"; out="runs/main1/$run/merged-ckpt-25"
    [ -f "$src/adapter_model.safetensors" ] || { echo "missing $src"; continue; }
    [ -f "$ROOT/runs/main1/test_${run}-ckpt25_math.jsonl" ] && continue
    [ -f "$out/model.safetensors" ] || "$PYT" "$ROOT/scripts/main1_merge.py" \
        --adapter "$ROOT/$src" --out "$ROOT/$out" >/dev/null 2>&1
    name="final6-test-$sd"; g=$(pick_gpu)
    HANDOFF_GPU="$g" bash "$ROOT/scripts/gpu_run.sh" "$name" 7973 \
        "$ROOT/scripts/test_eval.py" --model-path "$ROOT/$out" \
        --run-name "${run}-ckpt25" || continue
    while ! grep -q WRAPPER_EXIT "$ROOT/audit/logs/$name.log" 2>/dev/null; do sleep 30; done
    echo "$(date '+%H:%M:%S') $name -> $(grep -h '\[ALERT\]' "$ROOT/audit/$name.runlog" 2>/dev/null | tail -1)"
done
echo "$(date '+%H:%M:%S') final6 training and TEST done"
