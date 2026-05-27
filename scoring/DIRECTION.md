# Research Direction

## Research Problem
The paper addresses nomological measurement: how to infer large-scale
relationships among questionnaire indicators and latent constructs from text.
The central research question is whether text-based similarity scores can
identify psychometrically related indicators reliably enough to support
construct-mapping workflows.

## Core Contribution
The contribution is a scalable text-based approach to survey-indicator
similarity, followed by similarity-based construct analysis. Future
improvements should remain in this problem family rather than replacing the
task with external construct lookup or manual curation.

## Approach Scope
In-bounds work includes better use of the fixed training labels, stronger text
representations, improved normalization, robust calibration, and better scoring
or projection methods for indicator similarity.

## Out of Bounds
Out-of-bounds work includes replacing the task with supervised classification
over construct names, using an external database lookup of questionnaire
constructs, switching to a much larger embedding API, or training on additional
external questionnaire corpora for the standard score.
