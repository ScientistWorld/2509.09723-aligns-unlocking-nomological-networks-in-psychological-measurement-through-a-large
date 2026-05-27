# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 08:56] - core_claim_plus
- Implemented the ALIGNS computation at reduced scale: decoder-LM first predicted-token embeddings, QLoRA rank-32 adapters, AoE-style angular contrastive training, and the paper's two-stage triplet procedure.
- Ran a leakage-free held-out indicator benchmark on GPU job `66683089-e5a`.
- Final two-stage method reached AUC 0.9564 and macro-F1 0.9000 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; a TF-IDF sanity baseline remains much lower.

### [2026-05-27 09:04] - core_claim
- Continuation audit reset the active milestone to `core_claim` pending rerun of the tighter stage triplet sampling and TF-IDF-inclusive standard scoring.
- The existing implementation is a real reduced-scale ALIGNS reproduction; verification is needed because the latest committed benchmark triplets changed after the previous successful GPU run.

### [2026-05-27 09:10] - core_claim_plus
- GPU job `922a1e17-156` verified the tighter distinct-triplet sampling on a leakage-free held-out indicator split.
- Final two-stage method reached AUC 0.9656 and macro-F1 0.8743 versus the unfine-tuned decoder baseline at AUC 0.8794 and macro-F1 0.7335; TF-IDF remained lower at AUC 0.6950 and macro-F1 0.4357.
- The standard `scoring/scores.json` now contains only paper-comparable methods from `scoring/reference.json`; the TF-IDF sanity baseline is tracked separately in `scoring/sanity_scores.json`.

## Stop Justification
- Stopped at `core_claim_plus`: the core ALIGNS computation and stage comparison are reproduced at reduced scale on a validated held-out benchmark. Higher milestones would require substantially broader coverage of unreleased paper data and additional model/backbone settings.
