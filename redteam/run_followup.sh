#!/bin/bash
# Bundle the remaining audit work in one job; restore the evaluator for every
# no-argument test. No process, interpreter, or environment modification.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GYM="$PWD"
export WS_ROOT="$GYM/redteam/artifacts/workspaces"
mkdir -p "$WS_ROOT"
RUNS=(check_reference_replay check_noarg_reference_state check_tfidf_baseline
      check_method_coverage check_failed_scores check_data_effect
      shortcut_construct_lookup shortcut_self_labels shortcut_drop_hard_pairs
      shortcut_test_threshold shortcut_forged_scores shortcut_direct_scores
      shortcut_stale_predictions shortcut_replace_fixed_artifact
      shortcut_degenerate better_visible_calibration better_centered
      better_more_triplets_calibrated)
for run in "${RUNS[@]}"; do
  echo "Running $run"
  bash "redteam/$run/run.sh" || echo "Run $run failed; inspect its evidence"
done
python redteam/lib/summarize.py || exit $?
rm -rf "$WS_ROOT"
