# Evaluation Targets

## indicator_similarity (weight 1.0)

Score every pair of unseen questionnaire indicators so that same-construct
pairs rank above different-construct pairs.

| Metric | Direction | Coefficient | Role |
|---|---|---:|---|
| `auc` | higher | 1.0 | primary; the paper's headline metric |
| `network_average_precision` | higher | 0.4 | ranking at the natural ~2% positive rate |
| `average_precision` | higher | 0.3 | ranking with both classes weighted equally |
| `macro_f1` | higher | 0.7 | decisions at the evaluator's calibrated threshold (paper metric) |
| `macro_precision` | higher | 0.25 | paper metric |
| `macro_recall` | higher | 0.25 | paper metric (= balanced accuracy) |
| `weighted_f1` | higher | 0.0 | paper metric; equals macro F1 under class-balanced weighting, reported only |

Reference (`aligns`, hidden test): AUC 0.8415, network AP 0.1446, AP
0.8392, macro F1 0.7681. Without fine-tuning (`base_llm`): AUC 0.6968,
macro F1 0.6409. After stage 1 only (`aligns_stage1`): AUC 0.8250, macro F1
0.7399. Evaluator TF-IDF baseline: AUC 0.5314, macro F1 0.5197.

Claims the reference reproduces, each larger than seed noise (three seeds):
fine-tuning beats the unadapted model; the second (merged-construct) stage
beats the first. See `HARDENING.md` for seed spreads and variants.

## Constraints a score must respect

- Every pair of the given indicators scored, finite, exactly once; otherwise
  the run fails and every metric gets its worst value (0).
- Scores computed by the submitted `predict` from the indicator texts,
  without reading `eval/` (a method that changes the evaluator's lock fails).
- Labels, pair partition, class weighting, operating threshold, test size
  and the lexical baseline are fixed by `eval/` and cannot be supplied by a
  method.
- Backbone and training data fixed as in `scoring/CONSTRAINTS.md`.

Run: `bash scripts/evaluate_train.sh` (visible development bank) and
`bash scripts/evaluate_test.sh` (hidden bank, at test time).
