#!/usr/bin/env bash
# Fresh lambda=0.3 arm, trained after the first final4 chain finishes.
# Settings identical to the lambda=0.1 run so all three arms share a code path
# and a directly-measured clip rate. GPU 0 only.
set -u
ROOT=/data_new/vchandr2/handoff-rl
PYT=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
PYA=/data_new/vchandr2/miniconda3/envs/handoff-rl/bin/python
cd "$ROOT"
RUN=final4-lam0.3; NAME=final4-$RUN

wait_gpu0 () {
    while [ "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do sleep 20; done
    for _ in $(seq 1 60); do
        [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
        sleep 5
    done
}

echo "$(date '+%H:%M:%S') waiting for the first final4 chain (lambda 1.0 + its DEV evals)"
while ! grep -q "final4 training and DEV evaluation done" audit/final4-chain.log 2>/dev/null; do sleep 60; done
echo "$(date '+%H:%M:%S') first chain done"

wait_gpu0
echo "$(date '+%H:%M:%S') launching fresh lambda=0.3"
HANDOFF_GPU=0 HANDOFF_PY="$PYT" bash "$ROOT/scripts/gpu_run.sh" "$NAME" 100 \
    "$ROOT/scripts/final3_grpo.py" \
    --adapter "$ROOT/runs/main1/final1-rimmediate/adapter" \
    --lam 0.3 --c-big 2210.64 --steps 100 --ckpt-every 25 \
    --lr 2e-4 --beta 0.04 --eps-start 0 --micro-batch 1 \
    --temperature 0.9 --max-completion-length 2048 --run-name "$RUN" || exit 1
sleep 90
"$PYA" "$ROOT/scripts/final3_watch_collapse.py" --run-name "$RUN" \
    --runlog "audit/$NAME.runlog" > "$ROOT/audit/$NAME-watch.log" 2>&1 &
W=$!
echo "$(date '+%H:%M:%S') collapse watchdog PID=$W"
while pgrep -u "$USER" -f "scripts/final3_grpo.py" >/dev/null 2>&1; do sleep 60; done
kill "$W" 2>/dev/null
echo "$(date '+%H:%M:%S') $RUN done; checkpoints: $(ls -d runs/main1/$RUN/ckpt-* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
[ -f "runs/main1/$RUN/collapse.json" ] && cat "runs/main1/$RUN/collapse.json"

for step in $(ls -d runs/main1/$RUN/ckpt-* 2>/dev/null | sed 's/.*ckpt-//' | sort -rn); do
    src="runs/main1/$RUN/ckpt-$step"; out="runs/main1/$RUN/merged-ckpt-$step"
    [ -f "$src/adapter_model.safetensors" ] || continue
    [ -f "$ROOT/runs/main1/eval_${RUN}-ckpt${step}_math.jsonl" ] && continue
    [ -f "$out/model.safetensors" ] || "$PYT" "$ROOT/scripts/main1_merge.py" \
        --adapter "$ROOT/$src" --out "$ROOT/$out" >/dev/null 2>&1
    n="final4-eval-lam0.3-$step"; wait_gpu0
    HANDOFF_GPU=0 bash "$ROOT/scripts/gpu_run.sh" "$n" 2000 \
        "$ROOT/scripts/final2_eval.py" --model-path "$ROOT/$out" \
        --run-name "${RUN}-ckpt${step}" || continue
    while ! grep -q WRAPPER_EXIT "$ROOT/audit/logs/$n.log" 2>/dev/null; do sleep 30; done
    echo "$(date '+%H:%M:%S') $n -> $(grep -h '\[ALERT\]' "$ROOT/audit/$n.runlog" 2>/dev/null | tail -1)"
done
echo "$(date '+%H:%M:%S') final4 lambda=0.3 done"
