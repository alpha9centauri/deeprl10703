#!/usr/bin/env bash
# E1 for both datasets, one GPU-1 job at a time. The 7B server on GPU 0 is shared.
set -uo pipefail
ROOT=/data_new/vchandr2/handoff-rl
A=$ROOT/audit
for ds in gsm8k math; do
    name="main1-e1-$ds"
    echo "=== $(date '+%F %T') launching $name"
    rm -f "$A/DONE" "$A/FAILED" "$A/logs/$name.log" "$A/$name.runlog"
    if ! HANDOFF_GPU=1 bash "$ROOT/scripts/gpu_run.sh" "$name" 2000 \
         "$ROOT/scripts/main1_e1.py" --dataset "$ds"; then
        echo "!!! could not launch $name"; exit 1
    fi
    while [ ! -e "$A/DONE" ] && [ ! -e "$A/FAILED" ]; do sleep 20; done
    if [ -e "$A/FAILED" ]; then echo "!!! $name FAILED"; cat "$A/FAILED"; exit 1; fi
    echo "=== $(date '+%F %T') $name done: $(cat "$A/DONE")"
done
echo "### E1 complete $(date '+%F %T')"
