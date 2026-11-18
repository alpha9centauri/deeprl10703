#!/usr/bin/env bash
# Stage 1 of prereg/PLAN_gateway_midway.md: the six conditions we can run here,
# on the frozen 100 dev questions per dataset, then scored.
#
#   set -a && . ./.env && set +a
#   bash scripts/run_stage1.sh
#
# Self route 2 is Varun's and is not here. Gateway 2 runs unrestricted, since
# matching Varun needs his first-worker and escalation rules; the plan allows the
# unrestricted variant so the 2-versus-3 comparison changes only the roster.
#
# A condition whose output directory already exists is left alone, so the
# sequence can be re-entered after a failure without redoing finished work.
set -uo pipefail

BUDGET=2048
CHUNK=256
SEED=10703
HOST=https://cadyh--handoff-rl-serve
: "${HANDOFF_WORKER_URLS:=$(printf '{"small":"%s-small.us-east.modal.direct","medium":"%s-medium.us-east.modal.direct","large":"%s-large.us-east.modal.direct"}' "$HOST" "$HOST" "$HOST")}"
export HANDOFF_WORKER_URLS

# name  mode  workers  extra flags
CONDITIONS=(
  "small|fixed|small|--fixed-worker small"
  "medium|fixed|medium|--fixed-worker medium"
  "large|fixed|large|--fixed-worker large"
  "gw2|checkpoint|small large|"
  "gw3|checkpoint|small medium large|"
  "gw3-initial|initial|small medium large|"
)

failed=()
for dataset in gsm8k math; do
  split=data/splits/${dataset}_dev.jsonl
  ids=prereg/stage1_ids_${dataset}.json
  for entry in "${CONDITIONS[@]}"; do
    IFS='|' read -r name mode workers extra <<<"$entry"
    out=runs/s1-${dataset}-${name}
    if [ -d "$out" ]; then
      echo "== $out exists, skipping"
      continue
    fi
    echo "== $out  mode=$mode workers=$workers"
    # shellcheck disable=SC2086
    if python scripts/run_gateway.py --backend remote --mode "$mode" \
        --workers $workers $extra \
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
done

if [ ${#failed[@]} -gt 0 ]; then
  echo "failed: ${failed[*]}"
  exit 1
fi
echo "all stage 1 conditions complete"
