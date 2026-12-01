#!/usr/bin/env bash
# gpu_run.sh <run_name> <total_questions> <child command ...>
#
# Launches one GPU job the same way fastvla-eval does: under audit/run_with_alert.py
# with a fresh RUN_LOG_NAME, in its own tmux window, never in the foreground.
#
# --no-wandb matches fastvla-eval's invocation and is required here for a second
# reason: run_with_alert.py is a verbatim copy and hardcodes
# project="vla-safety-interp", so its wandb mode would log this project's alerts
# into the old project. The handoff-rl summary numbers go to W&B separately
# (scripts/log_wandb.py), which is what step 10 asks for.
#
# GPU 1 only, one job at a time; both are checked before anything starts.
set -euo pipefail
NAME="${1:?usage: gpu_run.sh <run_name> <total> <cmd...>}"
TOTAL="${2:?need total}"
shift 2
CMD="$*"
[ -n "$CMD" ] || { echo "no child command given" >&2; exit 1; }

ROOT=/data_new/vchandr2/handoff-rl
# Part C runs in the separate training env; override with HANDOFF_PY.
PY=${HANDOFF_PY:-/data_new/vchandr2/miniconda3/envs/handoff-rl/bin/python}
LOG="$ROOT/audit/logs/$NAME.log"
mkdir -p "$ROOT/audit/logs"

# one GPU job at a time
# The pattern names the env interpreter as well as the script, so it matches an
# actual running job and not the shell that is launching one (whose command line
# also mentions run_gen.py).
JOBPAT="envs/handoff-rl/bin/python -u /data_new/vchandr2/handoff-rl/scripts/run_gen.py"
if pgrep -u "$USER" -f "$JOBPAT" >/dev/null 2>&1; then
    echo "refusing: a handoff-rl generation job is already running" >&2
    pgrep -u "$USER" -af "$JOBPAT" >&2
    exit 1
fi
# The target GPU must be free. HANDOFF_GPU defaults to 1, so every existing
# caller behaves exactly as before; the self-routing chain sets it explicitly
# because both cards belong to this user now and it takes whichever frees first.
GPU=${HANDOFF_GPU:-1}
BUSY=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$BUSY" -ne 0 ]; then
    echo "refusing: GPU $GPU has $BUSY compute process(es) running" >&2
    nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv >&2
    exit 1
fi
# A process can leave the compute-app list while CUDA is still handing its memory
# back, and the next job then OOMs claiming its share. Wait for the memory to
# actually come back, not just for the process to disappear.
FREE_MIB=${HANDOFF_FREE_MIB:-1000}
for _ in $(seq 1 60); do
    USED=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$USED" -le "$FREE_MIB" ] && break
    echo "waiting for GPU $GPU memory to drain: ${USED} MiB still held" >&2
    sleep 5
done
if [ -e "$LOG" ]; then
    echo "refusing: $LOG already exists (RUN_LOG_NAME must be fresh)" >&2
    exit 1
fi

rm -f "$ROOT/audit/DONE" "$ROOT/audit/FAILED"
tmux new-session -d -s handoff 2>/dev/null || true
# Pick the next free window index explicitly. Bare "new-window -t handoff" resolves
# the target relative to the session's current window and then fails with
# "create window failed: index N in use" when that slot is taken -- which is what
# stopped the handoff chain after its first job.
IDX=$(( $(tmux list-windows -t handoff -F '#{window_index}' | sort -n | tail -1) + 1 ))
tmux new-window -d -t "handoff:$IDX" -n "$NAME"
# Target the new window by INDEX, not by name. A name lookup is ambiguous as soon
# as two windows share a name -- which happens whenever a run is retried after a
# failed launch -- and tmux then refuses with "can't find window".
tmux send-keys -t "handoff:$IDX" \
  "CUDA_VISIBLE_DEVICES=$GPU HANDOFF_GPU=$GPU HF_HOME=$ROOT/hf_cache \
   DISPLACEMENT_CMD='CUDA_VISIBLE_DEVICES=$GPU HANDOFF_GPU=$GPU HF_HOME=$ROOT/hf_cache $PY -u $CMD' \
   DISPLACEMENT_TOTAL=$TOTAL RUN_LOG_NAME='$NAME.runlog' HEARTBEAT_SEC=600 \
   $PY -u $ROOT/audit/run_with_alert.py --no-wandb > '$LOG' 2>&1; \
   echo WRAPPER_EXIT=\$? >> '$LOG'" C-m
echo "launched '$NAME' in tmux handoff:$NAME"
echo "  wrapper log: $LOG"
echo "  child log:   $ROOT/audit/$NAME.runlog"
echo "  markers:     $ROOT/audit/{DONE,FAILED}"
