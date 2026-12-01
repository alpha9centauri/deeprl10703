#!/usr/bin/env bash
# run_chain.sh <chain_name> -- runs a list of GPU jobs one at a time.
#
# Each job still goes through scripts/gpu_run.sh, so each gets its own
# run_with_alert.py invocation, its own fresh RUN_LOG_NAME and its own tmux
# window. This script only enforces the ordering: it waits for one job's
# DONE/FAILED marker before launching the next, and stops the chain on a failure
# rather than running the rest against a broken state.
#
# Job list comes from stdin, one "<run_name> <total> <args...>" line per job.
set -uo pipefail
ROOT=/data_new/vchandr2/handoff-rl
A=$ROOT/audit
CHAIN="${1:?usage: run_chain.sh <chain_name> < joblist}"
GEN=$ROOT/scripts/run_gen.py

while read -r name total args; do
    [ -z "${name:-}" ] && continue
    case "$name" in \#*) continue;; esac
    echo "=== $(date '+%F %T') launching $name"
    # let the previous job's GPU memory actually come back before the next starts
    for _ in $(seq 1 60); do
        busy=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader | wc -l)
        [ "$busy" -eq 0 ] && break
        sleep 5
    done
    if ! bash "$ROOT/scripts/gpu_run.sh" "$name" "$total" "$GEN" $args; then
        echo "!!! $(date '+%F %T') could not launch $name -- chain stops"
        exit 1
    fi
    while [ ! -e "$A/DONE" ] && [ ! -e "$A/FAILED" ]; do sleep 10; done
    if [ -e "$A/FAILED" ]; then
        echo "!!! $(date '+%F %T') $name FAILED -- chain stops"
        cat "$A/FAILED"
        exit 1
    fi
    echo "=== $(date '+%F %T') $name done: $(cat "$A/DONE")"
done
echo "=== $(date '+%F %T') chain $CHAIN complete"
