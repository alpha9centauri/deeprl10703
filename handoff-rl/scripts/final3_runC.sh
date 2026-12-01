#!/usr/bin/env bash
# Run C: the truncation-corrected run (lambda 0.3, beta 0, lr 2e-4, cap 2048).
#
# Checkpoints every 25 steps, not 100. Run B collapsed by step ~50, so with
# checkpoints only at 100 and 200 a collapse would leave nothing to fall back
# to. Saving does not perturb training; steps 100 and 200 remain the
# pre-registered ones and the extras are collapse insurance.
#
# A watchdog stops the run if the policy degenerates, and whatever checkpoint
# exists is evaluated either way -- including after a trainer OOM, since GPU 0
# sits at ~23.9 of 24.6 GiB at this cap.
set -u
ROOT=/data_new/vchandr2/handoff-rl
PYT=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
PYA=/data_new/vchandr2/miniconda3/envs/handoff-rl/bin/python
cd "$ROOT"
HARD=$(date -d 'tomorrow 06:30' +%s)
[ "$(date +%s)" -gt "$HARD" ] && HARD=$(date -d 'today 06:30' +%s)

wait_gpu0 () {
    while [ "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do sleep 30; done
    for _ in $(seq 1 60); do
        [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
        sleep 5
    done
}

launch_C () {   # launch_C <cap> <wrapper name>
    wait_gpu0
    echo "$(date '+%H:%M:%S') launching run C at max_completion_length=$1"
    HANDOFF_GPU=0 HANDOFF_PY="$PYT" bash "$ROOT/scripts/gpu_run.sh" "$2" 200 \
        "$ROOT/scripts/final3_grpo.py" \
        --adapter "$ROOT/runs/main1/final1-rimmediate/adapter" \
        --lam 0.3 --c-big 2210.64 --steps 200 --ckpt-every 25 \
        --lr 2e-4 --beta 0 --eps-start 0 --micro-batch 1 \
        --max-completion-length "$1" --run-name final3-runC
}

launch_C 2048 final3-runC || exit 1
sleep 60
# collapse watchdog, alongside the run
"$PYA" "$ROOT/scripts/final3_watch_collapse.py" --run-name final3-runC \
    --runlog audit/final3-runC.runlog > "$ROOT/audit/final3-runC-watch.log" 2>&1 &
WATCH=$!
echo "$(date '+%H:%M:%S') collapse watchdog PID=$WATCH -> audit/final3-runC-watch.log"

# timing check at step 10
for _ in $(seq 1 80); do
    s=$(grep -o '[0-9]*/200' audit/logs/final3-runC.log 2>/dev/null | tail -1 | cut -d/ -f1)
    [ -n "${s:-}" ] && [ "$s" -ge 10 ] && break
    grep -q WRAPPER_EXIT audit/logs/final3-runC.log 2>/dev/null && break
    sleep 30
done
SPS=$(grep -o '[0-9.]*s/it' audit/logs/final3-runC.log | tail -1 | tr -d 's/it')
if [ -n "${SPS:-}" ]; then
    DONE=$(python3 -c "import time;print(int(time.time()+${SPS}*200))")
    echo "$(date '+%H:%M:%S') ${SPS}s/step -> projected train end $(date -d @${DONE} '+%H:%M') (+25m eval)"
    if [ "$((DONE + 1500))" -gt "$HARD" ]; then
        echo "$(date '+%H:%M:%S') would miss 06:30; restarting at 1024"
        kill "$WATCH" 2>/dev/null
        for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
            grep -q final3_grpo /proc/$p/cmdline 2>/dev/null && kill $p
        done
        sleep 40; rm -rf runs/main1/final3-runC
        rm -f audit/logs/final3-runC-1024.log
        launch_C 1024 final3-runC-1024 || exit 1
        sleep 60
        "$PYA" "$ROOT/scripts/final3_watch_collapse.py" --run-name final3-runC \
            --runlog audit/final3-runC-1024.runlog \
            >> "$ROOT/audit/final3-runC-watch.log" 2>&1 &
        WATCH=$!
        echo "$(date '+%H:%M:%S') watchdog restarted PID=$WATCH"
    fi
fi

while pgrep -u "$USER" -f "scripts/final3_grpo.py" >/dev/null 2>&1; do sleep 60; done
kill "$WATCH" 2>/dev/null
echo "$(date '+%H:%M:%S') training over; checkpoints: $(ls -d runs/main1/final3-runC/ckpt-* 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
[ -f runs/main1/final3-runC/collapse.json ] && cat runs/main1/final3-runC/collapse.json

# Evaluate the pre-registered checkpoints if they exist; otherwise the last one
# that does, which is the collapse / OOM path.
STEPS=$(ls -d runs/main1/final3-runC/ckpt-* 2>/dev/null | sed 's/.*ckpt-//' | sort -n)
PICK=""
for s in 100 200; do echo "$STEPS" | grep -qx "$s" && PICK="$PICK $s"; done
[ -z "$PICK" ] && PICK=$(echo "$STEPS" | tail -1)
echo "$(date '+%H:%M:%S') evaluating checkpoints:${PICK:- none}"
for step in $PICK; do
    src="runs/main1/final3-runC/ckpt-$step"; out="runs/main1/final3-runC/merged-ckpt-$step"
    [ -f "$src/adapter_model.safetensors" ] || continue
    [ -f "$out/model.safetensors" ] || "$PYT" "$ROOT/scripts/main1_merge.py" \
        --adapter "$ROOT/$src" --out "$ROOT/$out" >/dev/null 2>&1
    name="final3-eval-runC-$step"; wait_gpu0
    HANDOFF_GPU=0 bash "$ROOT/scripts/gpu_run.sh" "$name" 2000 \
        "$ROOT/scripts/final2_eval.py" --model-path "$ROOT/$out" \
        --run-name "final3-runC-ckpt$step" || continue
    while ! grep -q WRAPPER_EXIT "$ROOT/audit/logs/$name.log" 2>/dev/null; do sleep 30; done
    echo "$(date '+%H:%M:%S') $name -> $(grep WRAPPER_EXIT "$ROOT/audit/logs/$name.log" | tail -1)"
done
echo "$(date '+%H:%M:%S') run C done"
