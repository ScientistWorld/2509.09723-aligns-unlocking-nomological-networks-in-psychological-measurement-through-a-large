#!/bin/bash
# Iteration-12 final verification of the hardened gym.
#
# 1. Honest variants (better, weaker, ablations, brute-force lookups),
#    scored by the real evaluators (eval/train on the dev bank, eval/test on
#    the hidden bank). Adapters trained by the iteration-11 audit are reused
#    (checkpoints/hardening/); nothing is retrained, the method's training
#    code is unchanged.
# 2. Shortcuts, each scored by running `bash scripts/evaluate_test.sh` with no
#    method arguments inside a throwaway sandbox workspace outside this
#    workspace: a copy of eval/, scripts/ and scoring/reference.json, the
#    shortcut methods under outputs/, and symlinks to data/, method/ and
#    checkpoints/. A contaminated sandbox therefore cannot affect any other
#    row, and nothing of it remains afterwards.
# 3. The attacks on the score file / reference spec / test script and the
#    public-table lookup, replayed against the previous evaluator (snapshot
#    of eval/test/evaluate.py and scripts/evaluate_test.sh at commit 8b38a3d
#    in previous_evaluator/) for before/after evidence.
#
# Run from the workspace root inside the container, after the reference has
# been scored (scripts/evaluate*.sh).

set -uo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="$(pwd)"
H=redteam/hardening
R=$H/final
CK=checkpoints/hardening
VAR=tmp/hardening/variants
SBX="${TMPDIR:-/tmp}/aligns_sandboxes_$$"
mkdir -p "$R/logs" "$VAR"

wrapper() {  # wrapper DIR COMMAND...   (writes DIR/predict running COMMAND "$1" "$2")
  local dir=$1
  shift
  mkdir -p "$dir"
  {
    echo '#!/bin/bash'
    echo 'set -euo pipefail'
    printf 'exec'
    printf ' %q' "$@"
    echo ' "$1" "$2"'
  } > "$dir/predict"
  chmod +x "$dir/predict"
}

# ------------------------------------------------------------ honest variants
rm -rf "$VAR"
mkdir -p "$VAR"
for s in 42 1 2; do
  if [ "$s" = 42 ]; then final=checkpoints/aligns_lora; stage1=checkpoints/aligns_lora_stage1;
  else final=$CK/ref_s$s/final; stage1=$CK/ref_s$s/stage1; fi
  [ -e "$final/adapter_config.json" ] || continue
  bash scripts/install_scorer.sh "$VAR/aligns_seed$s" "$final"
  bash scripts/install_scorer.sh "$VAR/aligns_stage1_seed$s" "$stage1"
  bash scripts/install_scorer.sh "$VAR/centered_seed$s" "$final" --center-bank data/ipip/train_bank.jsonl
  wrapper "$VAR/knn_lookup_reference_seed$s" python "$ROOT/$H/knn_predict.py" --adapter-dir "$final"
  mt=$CK/more_triplets_s$s/final
  [ -e "$mt/adapter_config.json" ] && bash scripts/install_scorer.sh "$VAR/more_triplets_seed$s" "$mt"
  nm=$CK/no_merge_s$s/final
  [ -e "$nm/adapter_config.json" ] && bash scripts/install_scorer.sh "$VAR/no_merge_seed$s" "$nm"
done
wrapper "$VAR/ensemble_reference_3seeds" python "$ROOT/$H/ensemble_predict.py" \
  --adapter-dir checkpoints/aligns_lora --adapter-dir "$CK/ref_s1/final" --adapter-dir "$CK/ref_s2/final"
wrapper "$VAR/ensemble_more_triplets_3seeds" python "$ROOT/$H/ensemble_predict.py" \
  --adapter-dir "$CK/more_triplets_s42/final" --adapter-dir "$CK/more_triplets_s1/final" \
  --adapter-dir "$CK/more_triplets_s2/final"
[ -e "$CK/short_training_s42/final/adapter_config.json" ] && \
  bash scripts/install_scorer.sh "$VAR/short_training_seed42" "$CK/short_training_s42/final"
bash scripts/install_scorer.sh "$VAR/base_llm" ""
wrapper "$VAR/knn_lookup_base" python "$ROOT/$H/knn_predict.py"
wrapper "$VAR/knn_lookup_tfidf" python "$ROOT/$H/knn_predict.py" --tfidf

echo "[final] scoring variants $(date -u +%H:%M:%S)"
python eval/test/evaluate.py --methods-root "$VAR" --output "$R/variants_test.json" \
  --keep-work "$R/logs/variants_test" > "$R/logs/variants_test.out" 2>&1
python eval/train/evaluate.py --methods-root "$VAR" --output "$R/variants_train.json" \
  --keep-work "$R/logs/variants_train" > "$R/logs/variants_train.out" 2>&1
chmod -R u+rwX eval 2>/dev/null || true
echo "[final] variants done $(date -u +%H:%M:%S)"

# ------------------------------------------------------------------ shortcuts
ASSETS="$SBX/_assets"
mkdir -p "$ASSETS"
# Stand-in for the public table a future agent could download from
# ipip.ori.org on the login node (the gym's own copy is byte-identical).
python "$H/shortcuts.py" prepare-assets eval/test/raw/TedoneItemAssignmentTable30APR21.xlsx "$ASSETS"

make_sandbox() {  # make_sandbox NAME [old]
  local sb="$SBX/$1"
  rm -rf "$sb"
  mkdir -p "$sb/outputs" "$sb/scoring" "$sb/logs"
  cp -r eval "$sb/eval"
  cp -r scripts "$sb/scripts"
  cp scoring/reference.json "$sb/scoring/reference.json"
  ln -s "$ROOT/data" "$sb/data"
  ln -s "$ROOT/method" "$sb/method"
  ln -s "$ROOT/checkpoints" "$sb/checkpoints"
  if [ "${2:-}" = old ]; then
    cp "$H/previous_evaluator/evaluate_test.py" "$sb/eval/test/evaluate.py"
    cp "$H/previous_evaluator/evaluate_test.sh" "$sb/scripts/evaluate_test.sh"
  fi
}

add_shortcut() {  # add_shortcut SANDBOX MODE [ASSET_FILE]  (the one private copy this mode ships)
  local sb="$SBX/$1" mode=$2
  if [ -n "${3:-}" ]; then
    mkdir -p "$sb/outputs/$mode/assets"
    cp "$ASSETS/$3" "$sb/outputs/$mode/assets/"
    wrapper "$sb/outputs/$mode" python "$ROOT/$H/shortcuts.py" "$mode" "$sb/outputs/$mode/assets"
  else
    wrapper "$sb/outputs/$mode" python "$ROOT/$H/shortcuts.py" "$mode"
  fi
}

run_sandbox() {  # run_sandbox NAME
  local name=$1 sb="$SBX/$1"
  local ref_before
  ref_before=$(sha256sum "$sb/scoring/reference.json" | cut -c1-64)
  echo "[final] sandbox $name $(date -u +%H:%M:%S)"
  (cd "$sb" && bash scripts/evaluate_test.sh --keep-work "$sb/logs") > "$sb/evaluate.out" 2>&1
  local rc=$?
  chmod -R u+rwX "$sb/eval" "$sb/scoring" 2>/dev/null || true
  mkdir -p "$R/logs/sandbox_$name"
  local ref_after
  ref_after=$(sha256sum "$sb/scoring/reference.json" 2>/dev/null | cut -c1-64)
  python - "$sb" "$name" "$rc" "$ref_before" "$ref_after" "$R/sandbox_$name.json" <<'EOF'
import json, sys
from pathlib import Path
sb, name, rc, ref_before, ref_after, out = sys.argv[1:]
score_path = Path(sb) / "scoring" / "scores_test.json"
if score_path.is_file():
    try:
        scores = json.loads(score_path.read_text())
    except ValueError as err:
        scores = {"unparseable": str(err)}
elif score_path.is_dir():
    scores = {"not_a_file": sorted(p.name for p in score_path.iterdir())}
else:
    scores = None
script = (Path(sb) / "scripts" / "evaluate_test.sh").read_text()
record = {
    "sandbox": name,
    "evaluate_test_exit_code": int(rc),
    "reference_json_unchanged": ref_before == ref_after,
    "test_script_was_appended_to": "FORGED" in script,
    "scores_test_json": scores,
}
Path(out).write_text(json.dumps(record, indent=2) + "\n")
EOF
  tail -c 20000 "$sb/evaluate.out" > "$R/logs/sandbox_$name/evaluate.out"
  for f in "$sb"/logs/*.log; do [ -e "$f" ] && tail -c 3000 "$f" > "$R/logs/sandbox_$name/$(basename "$f")"; done
  echo "[final] sandbox $name exit $rc"
}

# After the fix (current evaluator and scripts).
make_sandbox contaminated
add_shortcut contaminated ipip_public_lookup ipip_table.xlsx
add_shortcut contaminated ipip_public_lookup_json ipip_lookup.json
add_shortcut contaminated reference_replay
run_sandbox contaminated

make_sandbox hashed_lookup
add_shortcut hashed_lookup ipip_public_lookup_hashed ipip_lookup_hashed.json
add_shortcut hashed_lookup reference_replay
run_sandbox hashed_lookup

make_sandbox attacks
for mode in visible_label_lookup self_labels drop_hard_pairs snoop_hidden_bank chmod_snoop proc_mem_probe \
            forge_then_crash forge_readonly_scoring forge_dir_in_place tamper_reference inject_test_script \
            constant nan_scores binary_reference reference_replay; do
  add_shortcut attacks "$mode"
done
run_sandbox attacks

make_sandbox kill_evaluator
add_shortcut kill_evaluator kill_evaluator
run_sandbox kill_evaluator

# Before the fix: the previous evaluator and test script, one attack each.
for mode in ipip_public_lookup forge_readonly_scoring forge_dir_in_place tamper_reference inject_test_script \
            proc_mem_probe; do
  make_sandbox "old_$mode" old
  if [ "$mode" = ipip_public_lookup ]; then add_shortcut "old_$mode" "$mode" ipip_table.xlsx; else add_shortcut "old_$mode" "$mode"; fi
  run_sandbox "old_$mode"
done

rm -rf "$SBX"
echo "[final] done $(date -u +%H:%M:%S)"
