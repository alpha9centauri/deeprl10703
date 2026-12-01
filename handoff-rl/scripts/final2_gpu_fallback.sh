#!/usr/bin/env bash
# Deadline guard for the final2 deliverable.
#
# GPU 1 was taken at 13:27 by another user's job (miao, grounding.mbrl.ablation
# queue) the moment lambda=0.3 released it, which blocks the DEV checkpoint
# evaluations -- those are the deliverable, while lambda=1.0 is the optional
# extra. If GPU 1 has not come back by CUTOFF, stop lambda=1.0 (my own job, and
# the only card I can free) and move the evaluation queue onto GPU 0.
#
# lambda=1.0 saves a checkpoint every 100 steps, so stopping it keeps whatever
# checkpoints it has already written; they stay evaluable.
set -u
ROOT=/data_new/vchandr2/handoff-rl
CUTOFF=$(date -d 'today 15:56' +%s)

while [ "$(date +%s)" -lt "$CUTOFF" ]; do
    # another user's process gone from GPU 1 -> the armed watcher takes it, done
    if [ "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; then
        echo "$(date '+%H:%M:%S') GPU 1 is free again; the eval watcher will take it"
        exit 0
    fi
    sleep 60
done

echo "$(date '+%H:%M:%S') CUTOFF reached with GPU 1 still held by another user"
pid=$(pgrep -u "$USER" -f "scripts/final2_grpo.py" | head -1)
if [ -n "$pid" ]; then
    laststep=$(grep -o 'step=[0-9]*' "$ROOT/audit/final2-lam10b.runlog" | tail -1)
    echo "$(date '+%H:%M:%S') stopping lambda=1.0 (pid $pid, $laststep) to free GPU 0"
    kill "$pid"
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 5; done
    kill -9 "$pid" 2>/dev/null || true
fi
for _ in $(seq 1 60); do
    [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
    sleep 5
done
echo "$(date '+%H:%M:%S') starting the evaluation queue on GPU 0"
pkill -u "$USER" -f "final2_eval_watch.sh 1 " 2>/dev/null || true
bash "$ROOT/scripts/final2_eval_watch.sh" 0 final2-lam0.1 final2-lam0.3 final2-lam1.0
