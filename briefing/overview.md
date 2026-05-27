# Overview

ALIGNS proposes a way to build large nomological networks for psychological
measurement by fine-tuning an LLM embedding space on validated questionnaire
indicators. Indicators measuring the same construct are pulled together, while
indicators from different constructs are pushed apart. The resulting embeddings
are used for item-similarity classification and downstream construct-network
analysis.

This reproduction packages the core item-similarity claim as a reusable gym:
train the ALIGNS-style contrastive adapter, write held-out pair scores, and
evaluate AUC/F1 metrics against a stable benchmark.
