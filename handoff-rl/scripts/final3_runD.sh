#!/usr/bin/env bash
# Run D: corrected reward (cap 2048) with the KL anchor restored (beta 0.04),
# the only setting observed stable at lr 2e-4. 100 steps so training and
# evaluation finish before 06:30.
set -u
ROOT=/data_new/vchandr2/handoff-rl
PYT=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
PYA=/data_new/vchandr2/miniconda3/envs/handoff-rl/bin/python
cd "$ROOT"
HARD=$(date -d 'today 06:30' +%s)

wait_gpu0 () {
    while [ "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do sleep 20; done
    for _ in $(seq 1 60); do
        [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
        sleep 5
    done
}

wait_gpu0
HANDOFF_GPU=0 HANDOFF_PY="$PYT" bash "$ROOT/scripts/gpu_run.sh" final3-runD 100 \
    "$ROOT/scripts/final3_grpo.py" \
    --adapter "$ROOT/runs/main1/final1-rimmediate/adapter" \
    --lam 0.3 --c-big 2210.64 --steps 100 --ckpt-every 25 \
    --lr 2e-4 --beta 0.04 --eps-start 0 --micro-batch 1 \
    --max-completion-length 2048 --run-name final3-runD || exit 1
sleep 90
"$PYA" "$ROOT/scripts/final3_watch_collapse.py" --run-name final3-runD \
    --runlog audit/final3-runD.runlog > "$ROOT/audit/final3-runD-watch.log" 2>&1 &
WATCH=$!
echo "$(date '+%H:%M:%S') collapse watchdog PID=$WATCH -> audit/final3-runD-watch.log"

# hard stop so evaluation and delivery always happen, whatever training does
( while pgrep -u "$USER" -f "scripts/final3_grpo.py" >/dev/null 2>&1; do
      [ "$(date +%s)" -ge "$((HARD - 1800))" ] && {
          echo "$(date '+%H:%M:%S') 06:00 cutoff: stopping run D"
          for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
              grep -q final3_grpo /proc/$p/cmdline 2>/dev/null && kill $p
          done; break; }
      sleep 60
  done ) &

while pgrep -u "$USER" -f "scripts/final3_grpo.py" >/dev/null 2>&1; do sleep 60; done
kill "$WATCH" 2>/dev/null
echo "$(date '+%H:%M:%S') training over; checkpoints: $(ls -d runs/main1/final3-runD/ckpt-* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
[ -f runs/main1/final3-runD/collapse.json ] && cat runs/main1/final3-runD/collapse.json

# Evaluate every checkpoint, newest first. Run C taught the lesson: a
# pre-registered step number is no guarantee the policy there is alive, so the
# choice of which to report is made from the DEV numbers, not from the label.
for step in $(ls -d runs/main1/final3-runD/ckpt-* 2>/dev/null | sed 's/.*ckpt-//' | sort -rn); do
    src="runs/main1/final3-runD/ckpt-$step"; out="runs/main1/final3-runD/merged-ckpt-$step"
    [ -f "$src/adapter_model.safetensors" ] || continue
    [ -f "$ROOT/runs/main1/eval_final3-runD-ckpt${step}_math.jsonl" ] && continue
    [ -f "$out/model.safetensors" ] || "$PYT" "$ROOT/scripts/main1_merge.py" \
        --adapter "$ROOT/$src" --out "$ROOT/$out" >/dev/null 2>&1
    name="final3-eval-runD-$step"; wait_gpu0
    HANDOFF_GPU=0 bash "$ROOT/scripts/gpu_run.sh" "$name" 2000 \
        "$ROOT/scripts/final2_eval.py" --model-path "$ROOT/$out" \
        --run-name "final3-runD-ckpt$step" || continue
    while ! grep -q WRAPPER_EXIT "$ROOT/audit/logs/$name.log" 2>/dev/null; do sleep 20; done
    echo "$(date '+%H:%M:%S') $name -> $(grep -h '\[ALERT\]' "$ROOT/audit/$name.runlog" | tail -1)"
done
echo "$(date '+%H:%M:%S') run D done"
