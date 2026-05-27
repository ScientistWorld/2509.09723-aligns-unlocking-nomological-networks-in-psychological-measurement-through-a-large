# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

## Stop Justification
- Completed at milestone `core_claim_plus`.
