# Evaluation Protocol

The primary experiment is `indicator_similarity`. It evaluates binary
classification of held-out indicator pairs using continuous similarity scores.
Evaluation code reads prediction artifacts; it does not rerun any method.

Prediction files are JSONL with one object per pair:

```json
{"id1": "anxiety_00", "id2": "anxiety_03", "label": 1, "score": 0.82}
```

`eval/evaluate_predictions.py` computes AUC from the continuous scores. When a
calibration prediction file is supplied, it selects the F1-optimal threshold on
that calibration split and applies the threshold to the held-out test split for
macro F1, macro precision, macro recall, and weighted F1. This is the standard
path used by `scripts/method.sh`, which supplies train-pair predictions for
calibration. If no calibration file is supplied, the evaluator falls back to
choosing a threshold on the evaluated file for ad hoc diagnostics.
`scripts/evaluate.sh` writes the required `scoring/scores.json`.

The paper reports these same metric families for its item-similarity
classification task. The reproduced environment uses the same metric scale, but
because the paper's raw data, code, and trained weights are not publicly
downloadable from the provided links, the runnable benchmark uses a compact
tracked indicator set.
