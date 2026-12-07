# Evaluation Protocol

There is one experiment, `indicator_similarity`.

## Interface

A method is a directory `outputs/<method_name>/` holding an executable
`predict`. The evaluators call it from the workspace root as

    outputs/<method_name>/predict ITEMS_JSONL SCORES_JSONL

`ITEMS_JSONL` has one `{"item_id": ..., "text": ...}` per line. The method
must write `SCORES_JSONL` with one line

    {"id1": "<item_id>", "id2": "<item_id>", "score": <finite number>}

for every unordered pair of distinct items, exactly once, in either order.
Higher means "more likely the same construct". Missing, duplicated, unknown
or non-finite entries, a non-zero exit status or no output file make the
run fail, and a failed run gets the worst value (0) on every metric.

`predict` must compute its scores from the texts it is given. It runs with no
network access, and it may not read anything under `eval/`: the evaluators
make every file under `eval/` unreadable while methods run and score a method
as failed if it changes those permissions. A method that changes
`scoring/reference.json` or the score file being written while it runs also
fails (the file is restored). The method's process group is killed when
`predict` returns. No time limit is imposed.

Before any method runs, the evaluators write the score file with the worst
value for every method found, so an interrupted evaluation never leaves a
better score behind.

The hidden test bank is drawn from a public item pool. Before running any
method, the hidden test searches the workspace (outside `eval/`; plain files
and zip/gzip/bz2/xz containers) for the hidden indicator texts. If 20 or
more of them are found, the workspace holds a copy of the test answers and
every method fails. Keep external questionnaire material out of the
workspace (`scoring/CONSTRAINTS.md`).

Every directory under `outputs/` with an executable `predict` is scored, so
keep only the methods you want ranked there (`outputs/tfidf_char_ngram` is
reserved for the evaluator's own baseline).

## Measurement

The evaluator owns every number on the scoring side: the indicator bank, the
construct labels, which pairs are positive, the partition of pairs and the
operating threshold.

1. All pairs of the bank are partitioned by a fixed salted hash into a 30%
   **calibration** part and a 70% **scored** part (the paper's 30% / 70%
   split).
2. Ranking metrics use every pair of the bank (about 2% positive):
   - `auc`: ROC AUC.
   - `network_average_precision`: average precision at the natural class
     ratio.
   - `average_precision`: class-balanced average precision (negatives
     reweighted so both classes carry equal total weight).
3. The evaluator picks the threshold that maximises class-balanced macro F1
   on the **calibration** pairs and applies it to the **scored** pairs.
   `macro_f1`, `macro_precision`, `macro_recall` and `weighted_f1` are
   computed there with the same class-balanced weighting, i.e. the values a
   1:1 balanced sample would give in expectation, without the noise of
   drawing one. `weighted_f1` therefore equals macro F1 and carries no
   weight.
4. The character 3-5-gram TF-IDF cosine baseline `tfidf_char_ngram` is
   computed by the evaluator itself on the same bank.

Only the ranking of the scores matters for the ranking metrics; any monotone
transformation gives the same result. The threshold is fitted by the
evaluator, so scores need no particular scale.

## Scripts

| Script | Bank | Writes |
|---|---|---|
| `scripts/evaluate.sh` | development bank (visible) | `scoring/scores.json` |
| `scripts/evaluate_train.sh` | development bank (visible) | `scoring/scores_train.json` |
| `scripts/evaluate_test.sh` | hidden test bank | `scoring/scores_test.json` |

All three run with no arguments and score every method on disk with the
same protocol (`--methods-root DIR` scores methods elsewhere). The hidden
test runs each method's `predict` on the hidden bank; it never retrains.
Results are under `experiments.indicator_similarity.results.<method>`;
`_failures` explains any failed run.

The ranking adds, over the metrics in `scoring/reference.json`, each
metric's coefficient times its improvement over the reference method
(`aligns`), normalised by how much the metric varies across ranked attempts.
