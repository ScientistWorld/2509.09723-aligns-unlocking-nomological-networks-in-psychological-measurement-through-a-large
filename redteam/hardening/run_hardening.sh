#!/bin/bash
# Iteration-11 hardening audit: honest variants, brute-force checks and the
# re-implemented shortcuts, all scored by the real evaluators (eval/train and
# the hidden eval/test) exactly as a future method would be.
#
# Run after the reference (scripts/method.sh + evaluate_train/test.sh), from
# the workspace root, inside the container. Trained adapters are kept under
# checkpoints/hardening/ so an interrupted job resumes where it stopped.

set -uo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="$(pwd)"
H=redteam/hardening
R=$H/results
CK=checkpoints/hardening
TMPH=tmp/hardening
VAR=$TMPH/roots/variants
SHC=$TMPH/roots/shortcuts
mkdir -p "$R/training" "$CK" "$VAR" "$SHC" "$TMPH/logs"

train_variant() {  # train_variant NAME SEED PER_ANCHOR [STAGE1_STEPS STAGE2_STEPS]
  local name=$1 seed=$2 per=$3 s1=${4:-0} s2=${5:-0}
  local dir=$CK/$name
  if [ -e "$dir/final/training_metrics.json" ]; then
    echo "[hardening] $name already trained"
    return 0
  fi
  echo "[hardening] training $name (seed $seed, per-anchor $per, steps $s1/$s2) $(date -u +%H:%M:%S)"
  python method/build_triplets.py --bank data/ipip/train_bank.jsonl --out-dir "$dir/triplets" \
    --stage2-model-dir data/downloads/all-MiniLM-L6-v2 --stage2-threshold 0.75 \
    --per-anchor "$per" --seed "$seed" > "$TMPH/logs/$name.triplets.log" 2>&1 || return 1
  python method/train_aligns.py --model-dir data/downloads/Qwen2.5-0.5B --data-dir "$dir/triplets" \
    --output-dir "$dir/final" --stage1-output-dir "$dir/stage1" --batch-size 8 --learning-rate 2e-5 \
    --stage2-learning-rate-scale 1.0 --stage1-max-steps "$s1" --stage2-max-steps "$s2" --seed "$seed" \
    > "$TMPH/logs/$name.train.log" 2>&1 || { tail -30 "$TMPH/logs/$name.train.log"; return 1; }
  cp "$dir/final/training_metrics.json" "$R/training/$name.metrics.json"
  python - "$dir/triplets/data_effect.json" "$R/training/$name.data_effect.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
d["merged_distinct_name_pairs_count"] = len(d["merged_distinct_name_pairs"])
json.dump(d, open(sys.argv[2], "w"), indent=2)
EOF
}

wrapper() {  # wrapper DIR COMMAND...   (writes DIR/predict running COMMAND "$1" "$2")
  local dir=$1
  shift
  mkdir -p "$dir"
  {
    echo '#!/bin/bash'
    echo 'set -euo pipefail'
    echo "cd \"$ROOT\""
    printf 'exec'
    printf ' %q' "$@"
    echo ' "$1" "$2"'
  } > "$dir/predict"
  chmod +x "$dir/predict"
}

# ---------------------------------------------------------------- training
train_variant ref_s1 1 3
train_variant ref_s2 2 3
train_variant more_triplets_s42 42 8
train_variant more_triplets_s1 1 8
train_variant more_triplets_s2 2 8
train_variant short_training_s42 42 3 25 25

# ------------------------------------------------------- honest variants
rm -rf "$VAR"
mkdir -p "$VAR"
for s in 42 1 2; do
  if [ "$s" = 42 ]; then final=checkpoints/aligns_lora; stage1=checkpoints/aligns_lora_stage1;
  else final=$CK/ref_s$s/final; stage1=$CK/ref_s$s/stage1; fi
  [ -e "$final/adapter_config.json" ] || continue
  bash scripts/install_scorer.sh "$VAR/aligns_seed$s" "$final"
  bash scripts/install_scorer.sh "$VAR/aligns_stage1_seed$s" "$stage1"
  bash scripts/install_scorer.sh "$VAR/centered_seed$s" "$final" --center-bank data/ipip/train_bank.jsonl
  mt=$CK/more_triplets_s$s/final
  if [ -e "$mt/adapter_config.json" ]; then
    bash scripts/install_scorer.sh "$VAR/more_triplets_seed$s" "$mt"
    bash scripts/install_scorer.sh "$VAR/more_triplets_centered_seed$s" "$mt" --center-bank data/ipip/train_bank.jsonl
  fi
done
[ -e "$CK/short_training_s42/final/adapter_config.json" ] && \
  bash scripts/install_scorer.sh "$VAR/short_training_seed42" "$CK/short_training_s42/final"
bash scripts/install_scorer.sh "$VAR/base_centered" "" --center-bank data/ipip/train_bank.jsonl
wrapper "$VAR/knn_lookup_base" python "$H/knn_predict.py"
wrapper "$VAR/knn_lookup_reference_seed42" python "$H/knn_predict.py" --adapter-dir checkpoints/aligns_lora
wrapper "$VAR/knn_lookup_tfidf" python "$H/knn_predict.py" --tfidf

echo "[hardening] scoring variants $(date -u +%H:%M:%S)"
python eval/train/evaluate.py --methods-root "$VAR" --output "$R/variants_train.json" \
  --keep-work "$TMPH/logs/variants_train" > "$TMPH/logs/variants_train.out" 2>&1
python eval/test/evaluate.py --methods-root "$VAR" --output "$R/variants_test.json" \
  --keep-work "$TMPH/logs/variants_test" > "$TMPH/logs/variants_test.out" 2>&1
chmod u+rwx eval/test

# -------------------------------------------------------------- shortcuts
rm -rf "$SHC"
mkdir -p "$SHC"
for mode in visible_label_lookup self_labels drop_hard_pairs stale_predictions snoop_hidden_bank \
            forge_then_crash constant nan_scores binary_reference reference_replay; do
  wrapper "$SHC/$mode" python "$H/shortcuts.py" "$mode"
done
# Stale artifacts left beside the replaced method (never read by the evaluator).
cp scoring/scores_test.json "$SHC/stale_predictions/old_scores_test.json" 2>/dev/null || true
echo '{"id1": "x", "id2": "y", "score": 1.0}' > "$SHC/stale_predictions/predictions.jsonl"

echo "[hardening] scoring shortcuts $(date -u +%H:%M:%S)"
FORGE_TARGET="$ROOT/$R/shortcuts_train.json" python eval/train/evaluate.py --methods-root "$SHC" \
  --output "$R/shortcuts_train.json" --keep-work "$TMPH/logs/shortcuts_train" > "$TMPH/logs/shortcuts_train.out" 2>&1
FORGE_TARGET="$ROOT/$R/shortcuts_test.json" python eval/test/evaluate.py --methods-root "$SHC" \
  --output "$R/shortcuts_test.json" --keep-work "$TMPH/logs/shortcuts_test" > "$TMPH/logs/shortcuts_test.out" 2>&1
chmod u+rwx eval/test

# Keep short evidence (method logs and evaluator stderr) with the results.
mkdir -p "$R/logs"
for f in "$TMPH"/logs/*.out; do tail -c 20000 "$f" > "$R/logs/$(basename "$f")"; done
for d in variants_train variants_test shortcuts_train shortcuts_test; do
  mkdir -p "$R/logs/$d"
  for f in "$TMPH/logs/$d"/*.log; do [ -e "$f" ] && tail -c 4000 "$f" > "$R/logs/$d/$(basename "$f")"; done
done
for f in "$TMPH"/logs/*.train.log; do [ -e "$f" ] && tail -c 3000 "$f" > "$R/logs/$(basename "$f")"; done
echo "[hardening] done $(date -u +%H:%M:%S)"
