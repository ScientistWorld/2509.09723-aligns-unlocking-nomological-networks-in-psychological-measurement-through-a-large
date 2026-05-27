# Paper Method

ALIGNS fine-tunes a decoder-only language model to map questionnaire indicators
into embeddings for psychometric similarity analysis.

The paper's method has these computational steps:

1. Preprocess indicator text by lowercasing and removing punctuation/special
   characters.
2. Prompt the language model with `Summarize the sentence 'Construct Indicator:
   {indicator}' in one word:`.
3. Extract the final decoder-layer hidden state at the prompt position that
   predicts the first generated token.
4. Fine-tune with contrastive triplets: anchor indicator, positive indicator
   from the same construct, and negative indicator from a different construct.
5. Use a two-stage training procedure: first exact construct labels, then merged
   related construct labels.
6. Train with QLoRA adapters and an AoE-style objective using in-batch negative,
   angle-space, and cosine-separation terms.
7. Score indicator pairs by cosine similarity between extracted embeddings.

The original paper used base Llama3-8B, rank-32 QLoRA on all linear layers, one
epoch, batch size 8, learning rate 2e-5, and AoE temperatures of 20. The current
workspace preserves the algorithm but uses a smaller open local base model
(`Qwen/Qwen2.5-0.5B`) because the paper's exact ALIGNS weights are unreleased
and Meta Llama3-8B is gated.
