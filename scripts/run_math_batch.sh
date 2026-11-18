#!/usr/bin/env bash
# The cheap MATH follow-ups to stage 1, on the same 100 dev questions.
#
#   set -a && . ./.env && set +a
#   bash scripts/run_math_batch.sh
#
# Two replicates settle whether the stage 1 conf3 result survives the +/-4 drift
# floor recorded in prereg/PROTOCOL.md: conf3 and small are re-run with identical
# flags, so any movement is the serving stack and nothing else.
#
# Three controller variants each change one thing against s1-math-conf3. The
# hysteresis band lets the rule step back down a worker, which is the only decision
# that gives budget back. Starting at medium opens on the worker that scored best
# alone under this budget instead of on the floor. The last run combines them, and
# is the only one that changes two things at once, so it is read against the two
# single changes rather than against conf3.
#
# A condition whose output directory already exists is left alone.
set -uo pipefail

BUDGET=2048
CHUNK=256
SEED=10703
THRESHOLD=-0.0727
RETURN=-0.0552
HOST=https://cadyh--handoff-rl-serve
: "${HANDOFF_WORKER_URLS:=$(printf '{"small":"%s-small.us-east.modal.direct","medium":"%s-medium.us-east.modal.direct","large":"%s-large.us-east.modal.direct"}' "$HOST" "$HOST" "$HOST")}"
export HANDOFF_WORKER_URLS

# name  mode  extra flags
CONDITIONS=(
  "small-rep|fixed|--fixed-worker small"
  "conf3-rep|checkpoint|--router confidence --confidence-threshold $THRESHOLD"
  "conf3-hyst|checkpoint|--router confidence --confidence-threshold $THRESHOLD --confidence-return-threshold $RETURN"
  "conf3-med|checkpoint|--router confidence --confidence-threshold $THRESHOLD --start-worker medium"
  "conf3-med-hyst|checkpoint|--router confidence --confidence-threshold $THRESHOLD --confidence-return-threshold $RETURN --start-worker medium"
)

split=data/splits/math_dev.jsonl
ids=prereg/stage1_ids_math.json
failed=()
for entry in "${CONDITIONS[@]}"; do
  IFS='|' read -r name mode extra <<<"$entry"
  out=runs/s1c-math-${name}
  if [ -d "$out" ]; then
    echo "== $out exists, skipping"
    continue
  fi
  echo "== $out  mode=$mode  $extra"
  # shellcheck disable=SC2086
  if python scripts/run_gateway.py --backend remote --mode "$mode" \
      --workers small medium large $extra \
      --input "$split" --ids-file "$ids" \
      --budget "$BUDGET" --chunk-tokens "$CHUNK" --seed "$SEED" \
      --output-dir "$out" \
    && python scripts/gateway_summary.py "$out" --score-input "$split"; then
    echo "== $out done"
  else
    echo "== $out FAILED"
    failed+=("$out")
  fi
done

if [ ${#failed[@]} -gt 0 ]; then
  echo "failed: ${failed[*]}"
  exit 1
fi
echo "all MATH batch conditions complete"
