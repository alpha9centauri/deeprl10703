#!/usr/bin/env bash
# selfroute_chain.sh <gpu_id> <suffix>
#   suffix "" = full Week 5 test split; "_sub1200" = the seeded 1200/dataset fallback
#
# Runs every self-routing job one at a time on one GPU, each under
# run_with_alert.py in its own tmux window, stopping the chain on a failure.
# Small-model jobs are grouped first, then big-model jobs, to avoid reloading
# weights more than necessary.
set -uo pipefail
ROOT=/data_new/vchandr2/handoff-rl
A=$ROOT/audit
GPU="${1:?usage: selfroute_chain.sh <gpu_id> <suffix>}"
SUF="${2-}"
TAG="sr${SUF}"
# gpu_run.sh collapses its arguments with "$*", so an empty --split-suffix ""
# would vanish and the following flag would be read as its value. Pass the
# option only when it actually has a value.
if [ -n "$SUF" ]; then SUFARG=(--split-suffix "$SUF"); else SUFARG=(); fi
GEN=$ROOT/scripts/selfroute_gen.py
FUP=$ROOT/scripts/selfroute_followup.py

# n for the wrapper's progress denominator
if [ -n "$SUF" ]; then NG=1200; NM=1200; else NG=3473; NM=4500; fi

run () {  # run <name> <total> <script+args...>
    local name="$1"; local total="$2"; shift 2
    echo "=== $(date '+%F %T') launching $name on GPU $GPU"
    for _ in $(seq 1 120); do
        [ "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] && break
        sleep 5
    done
    if ! HANDOFF_GPU="$GPU" bash "$ROOT/scripts/gpu_run.sh" "$name" "$total" "$@"; then
        echo "!!! $(date '+%F %T') could not launch $name -- chain stops"; exit 1
    fi
    while [ ! -e "$A/DONE" ] && [ ! -e "$A/FAILED" ]; do sleep 10; done
    if [ -e "$A/FAILED" ]; then
        echo "!!! $(date '+%F %T') $name FAILED -- chain stops"; cat "$A/FAILED"; exit 1
    fi
    echo "=== $(date '+%F %T') $name done: $(cat "$A/DONE")"
}

echo "### chain start $(date '+%F %T')  GPU=$GPU  suffix='${SUF:-full}'"

# ---- small-model block (Qwen2.5-1.5B-Instruct) ----
run "${TAG}-A-gsm8k"   "$NG" "$GEN" --dataset gsm8k --model small --variant A "${SUFARG[@]}" --run-name "${TAG}-A-gsm8k"
run "${TAG}-A-math"    "$NM" "$GEN" --dataset math  --model small --variant A "${SUFARG[@]}" --run-name "${TAG}-A-math"
run "${TAG}-B-gsm8k"   "$NG" "$GEN" --dataset gsm8k --model small --variant B "${SUFARG[@]}" --run-name "${TAG}-B-gsm8k"
run "${TAG}-B-math"    "$NM" "$GEN" --dataset math  --model small --variant B "${SUFARG[@]}" --run-name "${TAG}-B-math"
run "${TAG}-refsmall-gsm8k" "$NG" "$GEN" --dataset gsm8k --model small --variant none "${SUFARG[@]}" --run-name "${TAG}-refsmall-gsm8k"
run "${TAG}-refsmall-math"  "$NM" "$GEN" --dataset math  --model small --variant none "${SUFARG[@]}" --run-name "${TAG}-refsmall-math"

# ---- big-model block (Qwen2.5-7B-Instruct) ----
run "${TAG}-Afu-gsm8k" "$NG" "$FUP" --dataset gsm8k --variant A "${SUFARG[@]}" --source-run "${TAG}-A-gsm8k" --run-name "${TAG}-Afu-gsm8k"
run "${TAG}-Afu-math"  "$NM" "$FUP" --dataset math  --variant A "${SUFARG[@]}" --source-run "${TAG}-A-math"  --run-name "${TAG}-Afu-math"
run "${TAG}-Bfu-gsm8k" "$NG" "$FUP" --dataset gsm8k --variant B "${SUFARG[@]}" --source-run "${TAG}-B-gsm8k" --run-name "${TAG}-Bfu-gsm8k"
run "${TAG}-Bfu-math"  "$NM" "$FUP" --dataset math  --variant B "${SUFARG[@]}" --source-run "${TAG}-B-math"  --run-name "${TAG}-Bfu-math"
run "${TAG}-refbig-gsm8k" "$NG" "$GEN" --dataset gsm8k --model big --variant none "${SUFARG[@]}" --run-name "${TAG}-refbig-gsm8k"
run "${TAG}-refbig-math"  "$NM" "$GEN" --dataset math  --model big --variant none "${SUFARG[@]}" --run-name "${TAG}-refbig-math"

echo "### chain complete $(date '+%F %T')"
