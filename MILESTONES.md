# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-27 08:10] - none
- Read the paper and extracted the ALIGNS algorithm: prompted decoder-LM hidden-state embeddings, two-stage triplet contrastive fine-tuning, QLoRA adapters, and cosine item-similarity evaluation.
- Verified that public resources do not currently include the ALIGNS weights, training data, code, or full nomological networks; only a small OSF appendix file is accessible.
- Implemented the paper's computational procedure at reduced scale with a fixed tracked indicator benchmark and downloaded a local open base model for compute-node use.
- Prepared the first GPU smoke job; milestone remains `none` until the method actually runs on the compute node.

### [2026-05-27 08:18] - core_claim
- GPU test job completed successfully.
- The unfine-tuned base embedding baseline reached AUC 0.8611 and macro-F1 0.7858 on the fixed indicator-similarity benchmark.
- The ALIGNS-style two-stage QLoRA triplet method reached AUC 0.9505 and macro-F1 0.9017, supporting the central claim that contrastive psychometric fine-tuning improves indicator similarity structure.
- Added stage-1 checkpoint export and evaluation for the next job to test the paper's two-stage training contribution.

## Stop Justification
- Not stopped. A follow-up job is being submitted to expand beyond the minimum core claim.
