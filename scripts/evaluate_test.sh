#!/bin/bash
# Held-out test-slice evaluator for the anti-shortcut benchmark.
#
# Mirrors scripts/evaluate.sh's prediction-spec contract:
#   ./scripts/evaluate_test.sh method_name=outputs/run/predictions.jsonl
#   ./scripts/evaluate_test.sh method_name=outputs/run/predictions.jsonl,outputs/run/train_predictions.jsonl
#
# With no arguments, outputs/*/predictions.jsonl artifacts are enumerated for
# methods already declared in scoring/scores.json or scoring/reference.json.
# If scoring/scores_train.json exists, the test evaluator requires the method
# set to match it exactly.

set -eu

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p scoring

method_name_for_dir() {
  case "$1" in
    base_llm) printf "%s" "qwen2_5_0_5b_base" ;;
    aligns_stage1) printf "%s" "qwen2_5_0_5b_aoe_stage1" ;;
    aligns) printf "%s" "qwen2_5_0_5b_aoe_stage2_sentence_cosine_075" ;;
    *) printf "%s" "$1" ;;
  esac
}

declared_methods() {
  python - <<'PY'
import json
from pathlib import Path

names = set()
for path in (Path("scoring/scores.json"), Path("scoring/reference.json")):
    if not path.exists():
        continue
    with path.open() as f:
        payload = json.load(f)
    for exp in payload.get("experiments", {}).values():
        for name in exp.get("results", {}):
            names.add(name)
for name in sorted(names):
    print(name)
PY
}

method_is_declared() {
  local candidate="$1"
  local declared
  for declared in "${allowed_methods[@]}"; do
    if [ "$candidate" = "$declared" ]; then
      return 0
    fi
  done
  return 1
}

args=()
if [ "$#" -eq 0 ]; then
  mapfile -t allowed_methods < <(declared_methods)
  if [ -d outputs ]; then
    while IFS= read -r prediction_path; do
      output_dir="$(dirname "$prediction_path")"
      output_name="$(basename "$output_dir")"
      method_name="$(method_name_for_dir "$output_name")"
      if ! method_is_declared "$method_name"; then
        echo "Skipping undeclared method output: ${method_name} (${prediction_path})" >&2
        continue
      fi
      spec="${method_name}=${prediction_path}"
      calibration_path="${output_dir}/train_predictions.jsonl"
      if [ -e "$calibration_path" ]; then
        spec="${spec},${calibration_path}"
      fi
      args+=(--predictions "$spec")
    done < <(find outputs -mindepth 2 -maxdepth 2 -name predictions.jsonl -print | sort)
  fi
else
  for spec in "$@"; do
    path="${spec#*=}"
    path="${path%%,*}"
    if [ -e "$path" ]; then
      args+=(--predictions "$spec")
    else
      echo "Skipping missing predictions: $spec" >&2
    fi
  done
fi

if [ "${#args[@]}" -eq 0 ]; then
  echo "No prediction files found to evaluate." >&2
  exit 1
fi

python eval/test/evaluate.py "${args[@]}" --output scoring/scores_test.json --train-scores scoring/scores_train.json
