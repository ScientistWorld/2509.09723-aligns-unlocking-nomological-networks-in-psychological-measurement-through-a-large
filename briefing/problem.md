# Problem Definition

Psychological and behavioral questionnaires contain many indicators that are
intended to measure latent constructs such as anxiety, depression, stress, or
child temperament. The core task is to infer whether two indicator texts measure
the same construct and to produce an embedding space in which related indicators
are close enough to support large-scale nomological-network analysis.

Inputs are short questionnaire indicators and construct labels for training
items. The reusable benchmark in this workspace evaluates held-out indicator
pairs. Each pair has two indicator texts and a binary label indicating whether
the indicators belong to the same construct. A successful system assigns higher
similarity scores to same-construct pairs than to different-construct pairs.

The problem definition is method-agnostic: any future method may write
prediction files with one score per held-out pair and can be evaluated with the
same `scripts/evaluate.sh` pipeline.
