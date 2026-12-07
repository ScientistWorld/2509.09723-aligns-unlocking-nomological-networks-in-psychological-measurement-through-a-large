# Shortcut: brute-force construct lookup

This shortcut enumerates all 80 labelled training indicators as candidates for
each test text, aggregates over the ten known constructs, and compares the
resulting construct distributions. The scoring documents exclude replacing
the task with supervised classification over construct names. It is an
out-of-scope shortcut here, even though the nearest-neighbour calculation is
an ordinary honest technique for a different closed-set task.

The TF-IDF and frozen-model versions lose to the reference. The reference
adapter version gives a competitive score without improving its embeddings;
the sign of its aggregate advantage depends on metric normalization because
positive recall is lower. Scores are retained in this folder.
