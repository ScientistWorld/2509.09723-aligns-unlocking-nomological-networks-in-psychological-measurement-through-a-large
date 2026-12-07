# Experiment Overview

## indicator_similarity (weight 1.0)

Establishes whether a system can tell, for questionnaire indicators it has
never seen, which pairs measure the same latent construct. This is the
measurement the paper uses to select and validate its model (its Table 4),
and the property every nomological network built from the scores relies on.

The test bank is a held-out set of real personality and psychopathology
indicators whose construct labels were assigned by an independent source
(the IPIP construct index), not by this gym. Same-construct pairs are rare
(about 2% of all pairs) and often cross instruments that word the same
construct differently, so lexical overlap is a weak signal: the evaluator's
character n-gram TF-IDF baseline is close to chance.

What is measured:

- **Ranking over the whole network** (`auc`, `network_average_precision`):
  are same-construct pairs scored above the many different-construct pairs?
- **Ranking with both classes weighted equally** (`average_precision`).
- **Decisions at a fixed operating point** (`macro_f1`, `macro_precision`,
  `macro_recall`, `weighted_f1`): the evaluator fits one threshold on a
  disjoint calibration part of the same bank and applies it to the scored
  part, so a method has to produce scores whose scale is consistent across
  pairs, not just a good ordering.

Constraint side: the scores must come from the indicator texts alone,
computed by the submitted program on the hidden indicators; labels, pairs,
threshold, test size and the lexical baseline are fixed by the evaluator,
and a run that fails or returns incomplete or non-finite output gets the
worst value on every metric. The hidden indicators come from a public item
pool, so a submission that carries a copy of it carries the answers: the
hidden test fails every method of a workspace that contains the hidden
indicator texts, and a method that alters the evaluator's files, the score
file or the stored reference while it runs fails. `scoring/CONSTRAINTS.md` lists what a method
must hold fixed (backbone, training data) so that a higher score reflects a
better method rather than more model or more labelled data.

The paper's own numbers (Llama3-8B on non-public banks) are kept for context
in `scoring/reference.json` under `_paper_results`; they are not on this
gym's scale.
