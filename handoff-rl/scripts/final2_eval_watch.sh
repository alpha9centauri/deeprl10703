#!/usr/bin/env bash
# final2_eval_watch.sh <GPU> <run> [<run> ...]
#
# Evaluate every checkpoint of the named runs on one GPU, in step order, as soon
# as the CPU merge watcher has turned each adapter into standalone weights.
# Serialised on purpose: gpu_run.sh refuses to start while the card is busy, so
# this polls the wrapper log for WRAPPER_EXIT before dispatching the next one.
set -u
ROOT=/data_new/vchandr2/handoff-rl
GPU="${1:?usage: final2_eval_watch.sh <GPU> <run>...}"
shift
DEADLINE=$(( $(date +%s) + 26*3600 ))
LOCKS="$ROOT/runs/main1/.final2_locks"; mkdir -p "$LOCKS"
# mkdir is atomic, so whichever queue creates the directory owns that job and
# the other moves on instead of dispatching the same checkpoint twice.
claim () { mkdir "$LOCKS/$1" 2>/dev/null; }

for run in "$@"; do
    lam=${run#final2-lam}
    for step in 100 200 300 400; do
        merged="$ROOT/runs/main1/$run/merged-ckpt-$step"
        name="final2-eval-lam$lam-$step"
        rn="final2-lam$lam-ckpt$step"
        [ -f "$ROOT/runs/main1/eval_${rn}_math.jsonl" ] && \
            { echo "$(date '+%H:%M:%S') already evaluated $rn"; continue; }
        claim "eval-$rn" || { echo "$(date '+%H:%M:%S') $rn claimed elsewhere"; continue; }
        # Wait for the merge -- but only while it can still arrive. A run that
        # was stopped early never writes its later checkpoints, and waiting on
        # one forever would strand the group-mix diagnostic behind it.
        waited=0
        while [ ! -f "$merged/model.safetensors" ]; do
            if [ ! -d "$ROOT/runs/main1/$run/ckpt-$step" ] \
               && ! pgrep -u "$USER" -f "scripts/final2_grpo.py" >/dev/null 2>&1; then
                echo "$(date '+%H:%M:%S') $run step $step was never written; skipping"
                continue 2
            fi
            [ "$waited" -ge 40 ] && { echo "giving up waiting for $merged"; continue 2; }
            [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "deadline waiting for $merged"; exit 1; }
            waited=$((waited + 1)); sleep 30
        done
        # wait for the card
        while [ "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do
            [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "deadline waiting for GPU $GPU"; exit 1; }
            sleep 30
        done
        echo "$(date '+%H:%M:%S') dispatching $name on GPU $GPU"
        HANDOFF_GPU="$GPU" bash "$ROOT/scripts/gpu_run.sh" "$name" 2000 \
            "$ROOT/scripts/final2_eval.py" --model-path "$merged" --run-name "$rn" \
            || { echo "dispatch failed for $name"; continue; }
        log="$ROOT/audit/logs/$name.log"
        while ! grep -q WRAPPER_EXIT "$log" 2>/dev/null; do
            [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "deadline during $name"; exit 1; }
            sleep 30
        done
        echo "$(date '+%H:%M:%S') $name -> $(grep WRAPPER_EXIT "$log" | tail -1)"
    done
done

# group-mix diagnostic: does the handoff decision vary inside a prompt group at
# all? Runs after the DEV evaluations, because those are the deliverable and
# this is a why. R-immediate goes first: it is the before-GRPO reference the
# checkpoints are compared against, and it is already merged, so it is the one
# measurement that cannot be lost to a late finish.
run_mix () {   # run_mix <merged dir> <tag>
    local merged="$1" tag="$2" name="final2-mix-$2" log
    [ -f "$merged/model.safetensors" ] || { echo "no weights at $merged"; return 1; }
    [ -f "$ROOT/runs/main1/final2_groupmix/$tag.json" ] && { echo "have $tag"; return 0; }
    claim "mix-$tag" || { echo "$tag claimed elsewhere"; return 0; }
    while [ "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do
        [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "deadline before $name"; return 1; }
        sleep 30
    done
    echo "$(date '+%H:%M:%S') dispatching $name on GPU $GPU"
    HANDOFF_GPU="$GPU" bash "$ROOT/scripts/gpu_run.sh" "$name" 320 \
        "$ROOT/scripts/final2_groupmix.py" --model-path "$merged" --tag "$tag" \
        || return 1
    log="$ROOT/audit/logs/$name.log"
    while ! grep -q WRAPPER_EXIT "$log" 2>/dev/null; do
        [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "deadline during $name"; return 1; }
        sleep 20
    done
    echo "$(date '+%H:%M:%S') $name -> $(grep WRAPPER_EXIT "$log" | tail -1)"
}

run_mix "$ROOT/runs/main1/final1-rimmediate/merged" "rimmediate" || true

for run in "$@"; do
    lam=${run#final2-lam}
    for step in 400 300; do
        merged="$ROOT/runs/main1/$run/merged-ckpt-$step"
        [ -f "$merged/model.safetensors" ] || continue
        run_mix "$merged" "lam$lam-ckpt$step" || true
        break   # one checkpoint per run is enough for the diagnostic
    done
done
echo "$(date '+%H:%M:%S') evaluation queue done"
