# Evaluation Targets

## Primary: indicator_similarity
Tests whether a system assigns higher similarity to questionnaire indicators
that measure the same latent construct than to indicators measuring different
constructs.

- **Primary metric**: `auc` (higher is better)
- **Supporting metrics**: `average_precision`, `macro_f1`,
  `macro_precision`, `macro_recall`, `weighted_f1`, `balanced_accuracy`,
  `positive_recall`, and `negative_recall` (higher is better)
- **Constraint metric**: `threshold` is reported for auditability but has zero
  scoring weight; future methods must still output continuous pair scores, not
  hard labels only.
- **Comparative constraint**: improvements should preserve the paper's
  constraint that the submitted scoring method outperform the unadapted text
  similarity baseline on the same data and model scale. The TF-IDF sanity
  baseline guards against lexical overlap shortcuts.
- **Sanity baseline**: `tfidf_char_ngram` is written to
  `scoring/sanity_scores.json` by the packaged reproduction run and should
  remain substantially below a successful submitted method; otherwise the
  benchmark is too lexical to assess nomological similarity quality. It is not
  included in `scoring/scores.json` because it is not a paper-reported method
  in `reference.json`.
- **Run**: `scripts/evaluate.sh method_name=path/to/predictions.jsonl`
