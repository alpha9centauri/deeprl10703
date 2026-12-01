#!/usr/bin/env bash
# Wait for either GPU to go idle, then run the self-routing chain on it.
#
# Touches nothing that is already running: it only reads the compute-process list
# for each card and launches when a card reports zero. A card is required to look
# idle on two consecutive polls before it is claimed, so a brief gap between one
# of the user's jobs ending and the next starting is not mistaken for the GPU
# being free.
#
# Fallback: if the chain has not started by FALLBACK_AT, switch to the seeded
# 1200-per-dataset subsample so delivery still lands before the deadline.
set -uo pipefail
ROOT=/data_new/vchandr2/handoff-rl
LOG=$ROOT/audit/logs/selfroute_watch.log
FALLBACK_AT=$(date -d "today 06:00" +%s)
[ "$(date +%s)" -gt "$FALLBACK_AT" ] && FALLBACK_AT=$(date -d "tomorrow 06:00" +%s)

say () { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }

say "watcher armed. polling GPU 0 and GPU 1 every 60s."
say "fallback to the 1200/dataset subsample if not started by $(date -d @$FALLBACK_AT '+%F %T')"

free0=0; free1=0
while true; do
    n0=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)
    n1=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader | wc -l)
    [ "$n0" -eq 0 ] && free0=$((free0+1)) || free0=0
    [ "$n1" -eq 0 ] && free1=$((free1+1)) || free1=0

    PICK=""
    [ "$free0" -ge 2 ] && PICK=0
    [ "$free1" -ge 2 ] && PICK=1

    if [ -n "$PICK" ]; then
        SUF=""
        [ "$(date +%s)" -ge "$FALLBACK_AT" ] && SUF="_sub1200"
        say "GPU $PICK is idle on two consecutive polls -- starting chain, suffix='${SUF:-full}'"
        bash "$ROOT/scripts/selfroute_chain.sh" "$PICK" "$SUF" \
            >> "$ROOT/audit/logs/selfroute_chain.log" 2>&1
        rc=$?
        say "chain exited rc=$rc"
        exit $rc
    fi

    if [ "$(( $(date +%s) % 1800 ))" -lt 60 ]; then
        say "still waiting. GPU0=$n0 proc(s), GPU1=$n1 proc(s)"
    fi
    sleep 60
done
