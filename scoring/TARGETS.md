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
- **Run**: `scripts/evaluate.sh method_name=path/to/predictions.jsonl`
