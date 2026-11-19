#!/usr/bin/env bash
# Stage 2 of prereg/PREREG_week5_stage2.md: drift across the MATH condition set,
# then the budget curve on both datasets.
#
#   set -a && . ./.env && set +a
#   bash scripts/run_stage2.sh
#
# Ordered so the most informative runs land first. Experiment A sizes the drift
# floor that every stage 1 number is read against, so it goes before the curve. The
# MATH curve goes before the GSM8K one, since MATH is where pairs resolve. Stopping
# the script part way leaves a usable prefix rather than a useless half.
#
# Each experiment A condition repeats its stage 1 roster exactly, down to the
# single-worker roster the fixed conditions used, so the only thing that varies
# between a pair is the serving stack. A condition whose output directory already
# exists is left alone, so this can be re-entered after a failure; the stage 1
# replicates of small and conf3 are runs/s1c-math-small-rep and
# runs/s1c-math-conf3-rep and are not redone here.
set -uo pipefail

CHUNK=256
SEED=10703
THRESHOLD_MATH=-0.0727
THRESHOLD_GSM8K=-0.0854
HOST=https://cadyh--handoff-rl-serve
: "${HANDOFF_WORKER_URLS:=$(printf '{"small":"%s-small.us-east.modal.direct","medium":"%s-medium.us-east.modal.direct","large":"%s-large.us-east.modal.direct"}' "$HOST" "$HOST" "$HOST")}"
export HANDOFF_WORKER_URLS

failed=()

# run <out> <dataset> <budget> <mode> <roster> [extra flags...]
# roster is a space-separated worker list and is word-split on purpose, which is
# why this script is bash and not zsh.
run() {
  local out=$1 dataset=$2 budget=$3 mode=$4 roster=$5
  shift 5
  if [ -d "$out" ]; then
    echo "== $out exists, skipping"
    return 0
  fi
  echo "== $out  budget=$budget mode=$mode roster='$roster' $*"
  # shellcheck disable=SC2086
  if python scripts/run_gateway.py --backend remote --mode "$mode" \
      --workers $roster "$@" \
      --input "data/splits/${dataset}_dev.jsonl" \
      --ids-file "prereg/stage1_ids_${dataset}.json" \
      --budget "$budget" --chunk-tokens "$CHUNK" --seed "$SEED" \
      --output-dir "$out" \
    && python scripts/gateway_summary.py "$out" \
         --score-input "data/splits/${dataset}_dev.jsonl"; then
    echo "== $out done"
  else
    echo "== $out FAILED"
    failed+=("$out")
  fi
}

echo "### experiment A: drift across the MATH condition set"
run runs/s1r-math-medium      math 2048 fixed      "medium" --fixed-worker medium
run runs/s1r-math-large       math 2048 fixed      "large"  --fixed-worker large
run runs/s1r-math-gw2         math 2048 checkpoint "small large"
run runs/s1r-math-gw3         math 2048 checkpoint "small medium large"
run runs/s1r-math-gw3-initial math 2048 initial    "small medium large"
run runs/s1r-math-conf2       math 2048 checkpoint "small large" \
    --router confidence --confidence-threshold "$THRESHOLD_MATH"

echo "### experiment B: the budget curve"
for dataset in math gsm8k; do
  if [ "$dataset" = "math" ]; then threshold=$THRESHOLD_MATH; else threshold=$THRESHOLD_GSM8K; fi
  for budget in 1024 4096; do
    tag=runs/s2-${dataset}-b${budget}
    run "${tag}-small"  "$dataset" "$budget" fixed      "small"  --fixed-worker small
    run "${tag}-medium" "$dataset" "$budget" fixed      "medium" --fixed-worker medium
    run "${tag}-large"  "$dataset" "$budget" fixed      "large"  --fixed-worker large
    run "${tag}-gw3"    "$dataset" "$budget" checkpoint "small medium large"
    run "${tag}-conf3"  "$dataset" "$budget" checkpoint "small medium large" \
        --router confidence --confidence-threshold "$threshold"
  done
done

if [ ${#failed[@]} -gt 0 ]; then
  echo "failed: ${failed[*]}"
  exit 1
fi
echo "all stage 2 conditions complete"
