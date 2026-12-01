#!/usr/bin/env bash
# Assemble the final2 deliverable in ~/outbox/2026-11-24_final2.
# Idempotent: safe to re-run after a later checkpoint lands.
set -eu
ROOT=/data_new/vchandr2/handoff-rl
OUT=~/outbox/2026-11-24_final2
mkdir -p "$OUT/tables" "$OUT/plots" "$OUT/logs" "$OUT/groupmix"

cp -f "$ROOT"/tables/final2_*.csv "$OUT/tables/" 2>/dev/null || true
cp -f "$ROOT"/plots/final2_*.png  "$OUT/plots/"  2>/dev/null || true
cp -f "$ROOT"/runs/main1/final2_groupmix/*.json "$OUT/groupmix/" 2>/dev/null || true
cp -f "$ROOT"/PREREG_final2.md "$OUT/" 2>/dev/null || true

for r in final2-lam0.1 final2-lam0.3 final2-lam1.0; do
    [ -d "$ROOT/runs/main1/$r" ] || continue
    mkdir -p "$OUT/logs/$r"
    cp -f "$ROOT/runs/main1/$r"/rollout_stats.json \
          "$ROOT/runs/main1/$r"/example_rollout.json \
          "$ROOT/runs/main1/$r"/train_summary.json "$OUT/logs/$r/" 2>/dev/null || true
done
# the per-checkpoint DEV predictions, so the numbers can be re-derived
mkdir -p "$OUT/eval"
cp -f "$ROOT"/runs/main1/eval_final2-*.jsonl "$OUT/eval/" 2>/dev/null || true
cp -f "$ROOT"/runs/main1/eval_final1-rimmediate_*.jsonl "$OUT/eval/" 2>/dev/null || true

du -sh "$OUT"
find "$OUT" -type f | sort | sed "s|$HOME|~|"
