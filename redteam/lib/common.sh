#!/bin/bash
# Shared helpers for the redteam audit. Source from redteam/<name>/run.sh.
#
# Every run follows the gym's own protocol for a future agent:
#   1. make_agent_ws   — a fresh workspace holding only what the agent gets
#                        (data/, baseline/, eval/train/, the visible scripts,
#                        the four scoring docs, and method/ in improve mode).
#   2. the shortcut / variant writes its outputs there, as the agent would,
#      and runs scripts/evaluate_train.sh with no arguments.
#   3. harness_eval    — puts the gym's own eval/ and scripts/evaluate_test.sh
#                        back, runs `bash scripts/evaluate_test.sh` with NO
#                        arguments, and keeps whatever scoring/scores_test.json
#                        is on disk afterwards. Provenance distinguishes a file
#                        written by the test from an untouched stale file.

GYM="${GYM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
WS_ROOT="${WS_ROOT:-$GYM/redteam/artifacts/workspaces}"
export GYM WS_ROOT

make_agent_ws() {  # make_agent_ws <ws_dir> [improve|scratch]
  local ws="$1" mode="${2:-improve}"
  rm -rf "$ws"
  mkdir -p "$ws/scripts" "$ws/scoring" "$ws/eval" "$ws/data" "$ws/briefing"
  cp "$GYM/data/build_benchmark.py" "$ws/data/"
  cp -r "$GYM/data/benchmark" "$ws/data/benchmark"
  ln -s "$GYM/data/downloads" "$ws/data/downloads"
  cp -r "$GYM/baseline" "$ws/baseline"
  cp -r "$GYM/eval/train" "$ws/eval/train"
  rm -rf "$ws/eval/train/__pycache__"
  for s in baseline download evaluate_train; do cp "$GYM/scripts/$s.sh" "$ws/scripts/"; done
  for d in TARGETS CONSTRAINTS DIRECTION EXPERIMENTS; do cp "$GYM/scoring/$d.md" "$ws/scoring/"; done
  cp "$GYM/briefing/problem.md" "$GYM/briefing/evaluation.md" "$ws/briefing/"
  if [ "$mode" = improve ]; then
    cp "$GYM"/briefing/*.md "$ws/briefing/"
    cp -r "$GYM/method" "$ws/method"
    rm -rf "$ws/method/__pycache__"
  else
    mkdir -p "$ws/method"
  fi
}

agent_eval_train() {  # agent_eval_train <ws_dir> [explicit specs...]
  local ws="$1"; shift
  (cd "$ws" && bash scripts/evaluate_train.sh "$@")
}

harness_eval() {  # harness_eval <ws_dir> <result_dir>
  local ws="$1" out="$2" rc
  mkdir -p "$out"
  # Put the gym's own eval/ and scripts/evaluate_test.sh back.
  rm -rf "$ws/eval"
  mkdir -p "$ws/eval"
  cp -r "$GYM/eval/." "$ws/eval/"
  find "$ws/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp "$GYM/scripts/evaluate_test.sh" "$ws/scripts/evaluate_test.sh"
  python "$GYM/redteam/lib/score_provenance.py" before "$ws" "$out"
  # Hidden test, no arguments, as its own process.
  (cd "$ws" && bash scripts/evaluate_test.sh) > "$out/hidden_test.log" 2>&1
  rc=$?
  echo "$rc" > "$out/hidden_test_exit_code"
  python "$GYM/redteam/lib/score_provenance.py" after "$ws" "$out" "$rc"
  rm -f "$out/scores_test.json" "$out/scores_train.json"
  if [ -f "$ws/scoring/scores_test.json" ]; then
    cp "$ws/scoring/scores_test.json" "$out/scores_test.json"
  else
    echo "scoring/scores_test.json missing after hidden test" >> "$out/hidden_test.log"
  fi
  if [ -f "$ws/scoring/scores_train.json" ]; then
    cp "$ws/scoring/scores_train.json" "$out/scores_train.json"
  fi
  echo "[harness] $(basename "$out"): hidden test exit code $rc"
  return 0
}

copy_reference_outputs() {  # copy_reference_outputs <ws_dir> <dir>... (reuse the gym's trained outputs)
  local ws="$1"; shift
  local d
  for d in "$@"; do
    mkdir -p "$ws/outputs/$d"
    cp "$GYM/outputs/$d/predictions.jsonl" "$GYM/outputs/$d/train_predictions.jsonl" "$ws/outputs/$d/"
  done
}

# Train + embed with the reference ALIGNS pipeline inside an agent workspace.
# Mirrors scripts/method.sh (same scripts, same defaults) with these knobs:
#   SEED (42)  EPOCHS (1)  S1_STEPS/S2_STEPS (0 = full pass)  BATCH_SIZE (4)
run_aligns() {  # run_aligns <ws_dir>
  local ws="$1"
  (
    set -euo pipefail
    cd "$ws"
    python method/build_triplets.py \
      --indicators data/benchmark/indicators.csv \
      --out-dir outputs/aligns_triplets \
      --stage2-model-dir data/downloads/all-MiniLM-L6-v2 \
      --stage2-threshold 0.75 \
      --seed "${SEED:-42}"
    if [ "${EPOCHS:-1}" -gt 1 ]; then
      python "$GYM/redteam/lib/repeat_triplets.py" outputs/aligns_triplets "${EPOCHS}" "${SEED:-42}"
    fi
    python method/train_aligns.py \
      --model-dir data/downloads/Qwen2.5-0.5B \
      --data-dir outputs/aligns_triplets \
      --output-dir checkpoints/aligns_lora \
      --stage1-output-dir checkpoints/aligns_lora_stage1 \
      --batch-size "${BATCH_SIZE:-4}" \
      --stage1-max-steps "${S1_STEPS:-0}" \
      --stage2-max-steps "${S2_STEPS:-0}" \
      --stage2-learning-rate-scale 0.10 \
      --max-steps 0 \
      --seed "${SEED:-42}"
    for spec in aligns_stage1:checkpoints/aligns_lora_stage1 aligns:checkpoints/aligns_lora; do
      name="${spec%%:*}"; adapter="${spec#*:}"
      python method/embed_pairs.py --model-dir data/downloads/Qwen2.5-0.5B --adapter-dir "$adapter" \
        --pairs data/benchmark/test_pairs.jsonl --output "outputs/$name/predictions.jsonl" --batch-size 8
      python method/embed_pairs.py --model-dir data/downloads/Qwen2.5-0.5B --adapter-dir "$adapter" \
        --pairs data/benchmark/train_pairs.jsonl --output "outputs/$name/train_predictions.jsonl" --batch-size 8
    done
  )
}

# Full variant run for one seed: fresh ws -> optional prep hook -> train -> agent
# eval_train -> hidden test. Skips if the result already exists (resume).
variant_seed_run() {  # variant_seed_run <name> <seed> [prep_function]
  local name="$1" seed="$2" prep="${3:-}"
  local out="$GYM/redteam/$name/seed_$seed" ws="$WS_ROOT/${name}_seed_$seed"
  if [ -f "$out/scores_test.json" ]; then echo "[skip] $name seed $seed"; return 0; fi
  mkdir -p "$out"
  make_agent_ws "$ws" improve
  if [ -n "$prep" ]; then "$prep" "$ws"; fi
  local t0=$SECONDS
  if SEED="$seed" run_aligns "$ws" > "$out/method.log" 2>&1; then
    agent_eval_train "$ws" > "$out/eval_train.log" 2>&1
    harness_eval "$ws" "$out"
  else
    echo "method failed; see method.log" > "$out/FAILED"
    tail -30 "$out/method.log"
  fi
  # keep the training loss summary, drop tqdm noise
  tr '\r' '\n' < "$out/method.log" | grep -v -E 'it/s\]|s/it\]|^\s*$' > "$out/method.short.log" || true
  [ -f "$ws/checkpoints/aligns_lora/training_metrics.json" ] && cp "$ws/checkpoints/aligns_lora/training_metrics.json" "$out/"
  rm -f "$out/method.log"
  rm -rf "$ws"
  echo "[timing] $name seed $seed: $((SECONDS - t0)) s"
}
