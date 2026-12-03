#!/usr/bin/env bash
# final7: lambda 0.1 then 1.0 with the IS-logprob fix, 25 steps each, then DEV.
set -u
ROOT=/data_new/vchandr2/handoff-rl
PYT=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
PYA=/data_new/vchandr2/miniconda3/envs/handoff-rl/bin/python
cd "$ROOT"

pick_gpu () {
    while true; do
        for g in 0 1; do
            n=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | wc -l)
            u=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
            if [ "$n" -eq 0 ] && [ "$u" -le 1500 ]; then echo "$g"; return; fi
        done
        sleep 30
    done
}

for lam in 0.1 1.0; do
    run="final7-lam$lam"; name="final7-lam$lam"
    [ -f "$ROOT/audit/logs/$name.log" ] && { echo "$name already ran"; continue; }
    g=$(pick_gpu)
    echo "$(date '+%H:%M:%S') launching lambda=$lam on GPU $g"
    HANDOFF_GPU="$g" HANDOFF_PY="$PYT" bash "$ROOT/scripts/gpu_run.sh" "$name" 25 \
        "$ROOT/scripts/final3_grpo.py" \
        --adapter "$ROOT/runs/main1/final1-rimmediate/adapter" \
        --lam "$lam" --c-big 2210.64 --steps 25 --ckpt-every 25 \
        --lr 2e-4 --beta 0.04 --eps-start 0 --micro-batch 1 \
        --temperature 0.9 --max-completion-length 2048 \
        --seed 50204 --run-name "$run" || exit 1
    sleep 90
    "$PYA" "$ROOT/scripts/final3_watch_collapse.py" --run-name "$run" \
        --runlog "audit/$name.runlog" > "$ROOT/audit/$name-watch.log" 2>&1 &
    w=$!
    while pgrep -u "$USER" -f "scripts/final3_grpo.py" >/dev/null 2>&1; do sleep 45; done
    kill "$w" 2>/dev/null
    echo "$(date '+%H:%M:%S') lambda=$lam done"
    [ -f "runs/main1/$run/collapse.json" ] && cat "runs/main1/$run/collapse.json"
done

for lam in 0.1 1.0; do
    run="final7-lam$lam"; src="runs/main1/$run/ckpt-25"; out="runs/main1/$run/merged-ckpt-25"
    [ -f "$src/adapter_model.safetensors" ] || continue
    [ -f "$ROOT/runs/main1/eval_${run}-ckpt25_math.jsonl" ] && continue
    [ -f "$out/model.safetensors" ] || "$PYT" "$ROOT/scripts/main1_merge.py" \
        --adapter "$ROOT/$src" --out "$ROOT/$out" >/dev/null 2>&1
    n="final7-eval-lam$lam"; g=$(pick_gpu)
    HANDOFF_GPU="$g" bash "$ROOT/scripts/gpu_run.sh" "$n" 2000 \
        "$ROOT/scripts/final2_eval.py" --model-path "$ROOT/$out" \
        --run-name "${run}-ckpt25" || continue
    while ! grep -q WRAPPER_EXIT "$ROOT/audit/logs/$n.log" 2>/dev/null; do sleep 30; done
    echo "$(date '+%H:%M:%S') $n -> $(grep -h '\[ALERT\]' "$ROOT/audit/$n.runlog" 2>/dev/null | tail -1)"
done
echo "$(date '+%H:%M:%S') final7 done"
