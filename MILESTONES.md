# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 08:41] - core_claim_plus
- Implemented the ALIGNS computational pipeline at reduced scale: prompt-based decoder embeddings, first predicted-token hidden states, QLoRA adapters, and two-stage AoE-style triplet contrastive training.
- Ran the method end-to-end on the fixed indicator-similarity benchmark.
- Reproduced the core model-selection claim: the adapted embeddings substantially outperform the unfine-tuned base model, and stage-1/stage-2 variants are both scored.
- Packaged reusable method, baseline, evaluation, download, environment, and reproduction scripts.

## Stop Justification
- Completed at milestone `core_claim_plus`.
