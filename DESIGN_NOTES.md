> Historical note (iteration 11): this file describes the earlier compact benchmark and its prediction-file evaluator, both since replaced. The current gym is described in `briefing/`, `scoring/` and `HARDENING.md`.

# Train/Test Evaluation Design Notes

## Checks

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Confirmed the split evaluators read method-produced prediction artifacts from `outputs/*/predictions.jsonl` or explicit `method=path` specs; they do not rerun the method internally.
- Checked for train/test cross-imports and score stub files. No `scoring/scores_train.json` or `scoring/scores_test.json` files were present after this pass.
- Checked metric names in `scoring/reference.json` for paper-agreement targets. The metrics measure prediction quality directly, not deviation from published values.
- Ran `bash -n` on both split wrapper scripts.

## Changes

- Fixed a held-out leakage pattern in `eval/test/evaluate.py`: when no calibration file is passed, thresholded test metrics now reuse the visible train threshold from `scoring/scores_train.json` instead of fitting an optimal threshold on hidden test labels. If neither a calibration file nor a train threshold is available, the test evaluator fails with an explicit message.
- Added additional triangulation metrics to both split evaluators: `average_precision`, `balanced_accuracy`, `positive_recall`, and `negative_recall`. These make it harder for a method to game only AUC or a single thresholded F1 score.
- Added required `description` fields to every metric in `scoring/reference.json` and assigned coefficients to the new metrics. Ranking metrics still carry the main weight, while class-balance metrics catch one-class or threshold shortcuts.

## Runtime Concerns For Runner Iteration

- The test slice is a stratified hash split of the 120-row held-out prediction file, so each slice is small. Runner should watch for noisy train/test gaps and consider whether the added metrics fluctuate too much across methods.
- Default no-argument evaluation passes `outputs/*/train_predictions.jsonl` as calibration when present. That is preferable to hidden-label calibration, but future methods that only emit held-out predictions must run `scripts/evaluate_train.sh` before `scripts/evaluate_test.sh` so the visible threshold is available.
- `scoring/reference.json` now includes metrics that were not in the paper-reported `results` entries. This is intentional because paper values are context only; runner should verify the train/test score writer and scorer accept methods with the expanded metric set.
- The split is still row-level within the existing held-out benchmark rather than a construct-level OOD split. That keeps train/test difficulty calibrated, but it may not fully catch methods that overfit construct vocabulary across both slices.
