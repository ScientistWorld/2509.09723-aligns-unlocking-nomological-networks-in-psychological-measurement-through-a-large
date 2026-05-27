# Evaluation Targets

## Primary: indicator_similarity
Tests whether a system assigns higher similarity to questionnaire indicators
that measure the same latent construct than to indicators measuring different
constructs.

- **Primary metric**: `auc` (higher is better)
- **Supporting metrics**: `macro_f1`, `macro_precision`, `macro_recall`,
  `weighted_f1` (higher is better)
- **Constraint metric**: `threshold` is reported for auditability but has zero
  scoring weight; future methods must still output continuous pair scores, not
  hard labels only.
- **Sanity baseline**: `tfidf_char_ngram` is written to
  `scoring/sanity_scores.json` by `scripts/method.sh` and should remain
  substantially below the adapted decoder-LM method; otherwise the benchmark is
  too lexical to assess nomological embedding quality. It is not included in
  `scoring/scores.json` because it is not a paper-reported method in
  `reference.json`.
- **Run**: `scripts/evaluate.sh method_name=path/to/predictions.jsonl`
