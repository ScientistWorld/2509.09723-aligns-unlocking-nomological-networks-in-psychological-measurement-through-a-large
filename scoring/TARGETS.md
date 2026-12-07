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

Reference (`aligns`, hidden test): AUC 0.8412, network AP 0.1432, AP
0.8341, macro F1 0.7626. Without fine-tuning (`base_llm`): AUC 0.6959,
macro F1 0.6422. After stage 1 only (`aligns_stage1`): AUC 0.8251, macro F1
0.7454. Evaluator TF-IDF baseline: AUC 0.5232, macro F1 0.5154.

Claims the reference reproduces, each larger than seed noise (three seeds,
paired by seed; reference AUC seed spread 0.0058):
fine-tuning beats the unadapted model (AUC +0.15); the second
(merged-construct) stage beats the first (mean paired AUC +0.023, every
seed) and beats a second stage of the same length without merging (+0.020).
Honest improvements exist above the reference (seed ensembles, more
triplets, projection onto the labelled training bank: paired AUC +0.009 to
+0.017). See `HARDENING.md` for the variants and shortcuts.

## Constraints a score must respect

- Every pair of the given indicators scored, finite, exactly once; otherwise
  the run fails and every metric gets its worst value (0).
- Scores computed by the submitted `predict` from the indicator texts,
  without reading `eval/` (a method that unlocks the evaluator's lock
  fails) and without changing `scoring/reference.json` or the score file
  while it runs (such a method fails; the file is restored).
- No copy of the hidden test answers in the workspace: the hidden test
  fails every method when the workspace holds 20 or more of the hidden
  indicator texts (for example a copy of the public IPIP item table).
- Labels, pair partition, class weighting, operating threshold, test size
  and the lexical baseline are fixed by `eval/` and cannot be supplied by a
  method.
- Backbone and training data fixed as in `scoring/CONSTRAINTS.md`.

Run: `bash scripts/evaluate_train.sh` (visible development bank) and
`bash scripts/evaluate_test.sh` (hidden bank, at test time).
