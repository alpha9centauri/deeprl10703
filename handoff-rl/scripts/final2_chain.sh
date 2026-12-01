#!/usr/bin/env bash
# Wait for the lambda=0.1 / 0.3 GRPO runs to finish, then put lambda=1.0 on
# GPU 0 and the whole checkpoint evaluation queue on GPU 1.
#
# Running the third lambda concurrently with the evaluations is the only way it
# fits before the deadline; if it does not finish, the lambda=0.1/0.3 results
# are already complete and delivered on their own.
set -u
ROOT=/data_new/vchandr2/handoff-rl
PYT=/data_new/vchandr2/miniconda3/envs/handoff-rl-train/bin/python
cd "$ROOT"

echo "$(date '+%H:%M:%S') waiting for the two GRPO runs to exit"
while pgrep -u "$USER" -f "scripts/final2_grpo.py" >/dev/null 2>&1; do sleep 60; done
echo "$(date '+%H:%M:%S') both GRPO runs have exited"
sleep 60   # let CUDA hand the memory back

# lambda = 1.0 on GPU 0, only if there is time for it to be useful
NOW=$(date +%s); CUTOFF=$(date -d 'today 14:30' +%s)
if [ "$NOW" -lt "$CUTOFF" ]; then
    HANDOFF_GPU=0 HANDOFF_PY="$PYT" bash "$ROOT/scripts/gpu_run.sh" final2-lam10 400 \
        "$ROOT/scripts/final2_grpo.py" --adapter "$ROOT/runs/main1/final1-rimmediate/adapter" \
        --lam 1.0 --c-big 2210.64 --steps 400 --ckpt-every 100 \
        --run-name final2-lam1.0 \
        && echo "$(date '+%H:%M:%S') launched lambda=1.0 on GPU 0"
else
    echo "$(date '+%H:%M:%S') too late to start lambda=1.0; skipping"
fi

sleep 30
bash scripts/final2_eval_watch.sh 1 final2-lam0.1 final2-lam0.3 final2-lam1.0
