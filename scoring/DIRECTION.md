# Research Direction

## Research Problem
The paper addresses nomological measurement: how to infer large-scale
relationships among questionnaire indicators and latent constructs from text.
The central research question is whether language-model embeddings can be
adapted so that psychometrically related indicators occupy nearby positions in
embedding space.

## Core Contribution
The contribution is contrastive adaptation of decoder-LM hidden states for
survey-indicator similarity, followed by similarity-based construct analysis.
Future improvements should work on this family of psychometric embedding
methods.

## Approach Scope
In-bounds work includes improved triplet sampling, better construct-merging
rules, alternative contrastive or angular losses, adapter placement changes,
normalization choices, and projection or calibration methods for indicator
similarity scores.

## Out of Bounds
Out-of-bounds work includes replacing the task with supervised classification
over construct names, using an external database lookup of questionnaire
constructs, switching to a much larger embedding API, or training on additional
external questionnaire corpora for the standard score.
