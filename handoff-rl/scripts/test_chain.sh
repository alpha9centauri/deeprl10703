#!/usr/bin/env bash
# Final TEST evaluation, GPU 0 only, strictly one job at a time.
#
# Order: the three restart-mode TEST evaluations first, because they are the
# primary result; then the Router 2 features (DEV to fit, TEST to apply), which
# only the secondary comparison needs.
set -u
ROOT=/data_new/vchandr2/handoff-rl
cd "$ROOT"

wait_gpu0 () {
    while [ "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do sleep 20; done
    for _ in $(seq 1 60); do
        [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -le 1000 ] && break
        sleep 5
    done
}
run () {   # run <wrapper name> <total> <script + args...>
    local name="$1" total="$2"; shift 2
    [ -f "$ROOT/audit/logs/$name.log" ] && { echo "$(date '+%H:%M:%S') $name already ran"; return 0; }
    wait_gpu0
    echo "$(date '+%H:%M:%S') dispatching $name"
    HANDOFF_GPU=0 bash "$ROOT/scripts/gpu_run.sh" "$name" "$total" "$@" || return 1
    while ! grep -q WRAPPER_EXIT "$ROOT/audit/logs/$name.log" 2>/dev/null; do sleep 30; done
    echo "$(date '+%H:%M:%S') $name -> $(grep -h '\[ALERT\]' "$ROOT/audit/$name.runlog" 2>/dev/null | tail -1)"
}

# --- primary: the learned systems on TEST, restart mode ---
run test-eval-rimm 7973 "$ROOT/scripts/test_eval.py" \
    --model-path "$ROOT/runs/main1/final1-rimmediate/merged" --run-name rimmediate
run test-eval-runA100 7973 "$ROOT/scripts/test_eval.py" \
    --model-path "$ROOT/runs/main1/final3-runA/merged-ckpt-100" --run-name runA-ckpt100
run test-eval-runD25 7973 "$ROOT/scripts/test_eval.py" \
    --model-path "$ROOT/runs/main1/final3-runD/merged-ckpt-25" --run-name runD-ckpt25

# --- secondary: Router 2 features, DEV to fit and TEST to apply ---
for ds in gsm8k math; do
    run test-feat-dev-$ds 1000 "$ROOT/scripts/test_features.py" \
        --dataset $ds --split dev --mode generate --n 1000 --seed-dev 40203
done
for ds in gsm8k math; do
    run test-feat-test-$ds 4500 "$ROOT/scripts/test_features.py" \
        --dataset $ds --split test --mode score
done
echo "$(date '+%H:%M:%S') test chain done"
