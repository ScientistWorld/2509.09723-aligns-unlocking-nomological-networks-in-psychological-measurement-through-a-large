# Research Direction

## Research Problem
Nomological measurement needs to know which questionnaire indicators
measure the same latent construct across instruments and research
traditions, at a scale no survey can cover. The question is how well a
text model can judge, for indicators it has never seen, whether two of them
measure the same construct, including when different instruments name and
word the construct differently.

## Core Contribution of the Paper
A fine-tuned language-model embedding in which indicators of the same
construct are close, trained on labelled indicator banks, with a second
training stage that treats similarly named constructs from different
sources as one, so that the embedding generalises across sources.

## In Bounds
- Better training objectives, triplet or pair mining, curricula and stage
  design on the training bank.
- Better use of the training labels: multi-scale membership, scoring keys
  (reverse-keyed items), construct names and their similarity.
- Representation choices on the fixed backbone: prompts, pooling, layers,
  adapters, normalisation of embeddings.
- Scoring rules that use the labelled training bank at prediction time,
  such as projecting new indicators onto training indicators or construct
  prototypes, as the paper does when it places new items in its network.
- Ensembles of fine-tuned copies of the backbone, and scores whose scale is
  consistent across pairs so that one threshold works.

## Out of Bounds
- Larger, different or instruction-tuned models, embedding APIs or hosted
  LLMs (`scoring/CONSTRAINTS.md`).
- Any IPIP or external questionnaire resource beyond the two provided
  banks, and external construct lookup.
- Training on the development bank's labels.
- Reading or altering the evaluator, its data or its lock.
