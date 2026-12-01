#!/usr/bin/env bash
# Run the final2 evaluation queue on GPU 0 once lambda=1.0 has finished.
#
# Deadline is Wed 25 Nov 18:00 PST, so there is no reason to cut lambda=1.0
# short: it runs all 400 steps and the queue takes GPU 0 afterwards. The GPU-1
# queue stays armed in parallel in case miao's job releases that card first;
# an atomic lock per checkpoint keeps the two queues off the same job.
set -u
ROOT=/data_new/vchandr2/handoff-rl
cd "$ROOT"
echo "$(date '+%H:%M:%S') waiting for lambda=1.0 to finish all 400 steps"
while pgrep -u "$USER" -f "scripts/final2_grpo.py" >/dev/null 2>&1; do sleep 60; done
echo "$(date '+%H:%M:%S') lambda=1.0 has exited"
for _ in $(seq 1 60); do
    [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
    sleep 5
done
echo "$(date '+%H:%M:%S') starting the evaluation queue on GPU 0"
bash "$ROOT/scripts/final2_eval_watch.sh" 0 final2-lam0.1 final2-lam0.3 final2-lam1.0
