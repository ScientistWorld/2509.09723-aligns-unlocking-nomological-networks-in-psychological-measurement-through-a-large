# Experiment Overview

## indicator_similarity
This experiment tests the central measurement task: whether a model can
recognize when two questionnaire indicators are intended to measure the same
latent construct. It captures the paper's core claim that language-model
representations can encode psychometric relationships well enough to support
large-scale nomological mapping.

The packaged score also includes a character n-gram TF-IDF sanity baseline.
This is not a paper-reported model; it checks that the benchmark is not solved
by shallow lexical overlap alone.
