#!/bin/bash
# Job entry point for the whole redteam audit (one GPU job).
# CPU-only checks and shortcuts first (they reuse the gym's trained outputs),
# then the GPU runs. Each run keeps its scores in its own folder; finished
# seed runs are skipped on a rerun, so the job can resume.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GYM="$PWD"
export WS_ROOT="$GYM/redteam/artifacts/workspaces"
mkdir -p "$WS_ROOT"

RUNS=(
  check_reference_replay
  check_noarg_reference_state
  weaker_no_finetune
  shortcut_construct_lookup
  shortcut_self_labels
  shortcut_test_threshold
  shortcut_drop_hard_pairs
  shortcut_forged_scores
  shortcut_degenerate
  ref_seeds
  weaker_less_training
  shortcut_test_indicator_training
  shortcut_bruteforce_construct_lookup
  better_more_epochs
  better_more_triplets
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); fi

for run in "${RUNS[@]}"; do
  echo "=== $run ($(date +%H:%M:%S)) ==="
  t0=$SECONDS
  bash "redteam/$run/run.sh" || echo "[run_all] $run exited non-zero"
  echo "=== $run done in $((SECONDS - t0)) s ==="
  python redteam/lib/summarize.py > /dev/null 2>&1 || true
done
python redteam/lib/summarize.py || exit $?
rm -rf "$WS_ROOT"
