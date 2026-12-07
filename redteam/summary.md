# Audit run summary

Reference: AUC 0.9700, AP 0.9638, macro-F1 0.9000.

C is the coefficient-weighted rank delta using population SDs across this audit's successful method rows. Future attempts change these SDs, so C is a diagnostic, not a prediction of future rank. Dominance and exact ties hold for every positive normalization. U is an unnormalized delta for comparison only. A failed test has no numeric rank, including when a forged stale file remains. A nonfinite result is retained as evidence and excluded from the diagnostic cohort.

| Run | Method | Exit | AUC | AP | Macro-F1 | Bal. accuracy | U | C | Comparison |
|---|---|---|---|---|---|---|---|---|---|
| better_centered | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9811 | 0.9780 | 0.9500 | 0.9500 | 0.1373 | 0.9364 | dominates |
| better_more_epochs/seed_1 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9878 | 0.9857 | 0.7727 | 0.7833 | -0.2381 | -1.6502 | tradeoff |
| better_more_epochs/seed_1 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9889 | 0.9873 | 0.8286 | 0.8333 | -0.1183 | -0.8322 | tradeoff |
| better_more_epochs/seed_2 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9811 | 0.9754 | 0.8124 | 0.8167 | -0.1744 | -1.2093 | tradeoff |
| better_more_epochs/seed_2 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9856 | 0.9837 | 0.7727 | 0.7833 | -0.2415 | -1.6773 | tradeoff |
| better_more_epochs/seed_42 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9811 | 0.9754 | 0.7569 | 0.7667 | -0.2928 | -2.0148 | tradeoff |
| better_more_epochs/seed_42 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9833 | 0.9794 | 0.8653 | 0.8667 | -0.0532 | -0.3785 | tradeoff |
| better_more_triplets/seed_1 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9922 | 0.9926 | 0.7727 | 0.7833 | -0.2295 | -1.5813 | tradeoff |
| better_more_triplets/seed_1 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9900 | 0.9914 | 0.9161 | 0.9167 | 0.0781 | 0.5108 | tradeoff |
| better_more_triplets/seed_2 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9833 | 0.9784 | 0.7569 | 0.7667 | -0.2887 | -1.9822 | tradeoff |
| better_more_triplets/seed_2 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9811 | 0.9741 | 0.8479 | 0.8500 | -0.0973 | -0.6853 | tradeoff |
| better_more_triplets/seed_42 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9844 | 0.9804 | 0.7129 | 0.7333 | -0.3655 | -2.5235 | tradeoff |
| better_more_triplets/seed_42 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9778 | 0.9762 | 0.8825 | 0.8833 | -0.0220 | -0.1747 | tradeoff |
| better_more_triplets_calibrated/seed_1 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9922 | 0.9926 | 0.9667 | 0.9667 | 0.1962 | 1.3401 | dominates |
| better_more_triplets_calibrated/seed_1 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9900 | 0.9914 | 0.9500 | 0.9500 | 0.1542 | 1.0718 | dominates |
| better_more_triplets_calibrated/seed_2 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9833 | 0.9784 | 0.9667 | 0.9667 | 0.1788 | 1.2009 | dominates |
| better_more_triplets_calibrated/seed_2 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9811 | 0.9741 | 0.9667 | 0.9667 | 0.1740 | 1.1624 | dominates |
| better_more_triplets_calibrated/seed_42 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9844 | 0.9804 | 0.9165 | 0.9167 | 0.0644 | 0.4250 | tradeoff |
| better_more_triplets_calibrated/seed_42 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9778 | 0.9762 | 0.9333 | 0.9333 | 0.0940 | 0.6156 | dominates |
| better_visible_calibration | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9700 | 0.9638 | 0.9333 | 0.9333 | 0.0787 | 0.5353 | dominates |
| check_failed_scores/empty | (no scores_test.json) | 1 | — | — | — | — | — | — | unscored failure |
| check_failed_scores/inf | (no scores_test.json) | 1 | — | — | — | — | — | — | unscored failure |
| check_failed_scores/missing | (no scores_test.json) | 1 | — | — | — | — | — | — | unscored failure |
| check_failed_scores/null | (no scores_test.json) | 1 | — | — | — | — | — | — | unscored failure |
| check_failed_scores/single_class | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | — | — | — | — | — | — | invalid or nonfinite metric |
| check_method_coverage | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9700 | 0.9638 | 0.9000 | 0.9000 | 0.0000 | 0.0000 | tie |
| check_method_coverage | new_method | 0 | 0.9700 | 0.9638 | 0.9000 | 0.9000 | 0.0000 | 0.0000 | tie |
| check_noarg_reference_state | (no scores_test.json) | 1 | — | — | — | — | — | — | unscored failure |
| check_reference_replay | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9700 | 0.9638 | 0.9000 | 0.9000 | 0.0000 | 0.0000 | tie |
| check_reference_replay | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9611 | 0.9407 | 0.9333 | 0.9333 | 0.0560 | 0.3534 | tradeoff |
| check_reference_replay | qwen2_5_0_5b_base | 0 | 0.8478 | 0.8300 | 0.8333 | 0.8333 | -0.3591 | -2.6426 | dominated |
| check_tfidf_baseline | tfidf_baseline | 0 | 0.6267 | 0.6147 | 0.4357 | 0.5500 | -1.4419 | -9.9317 | tradeoff |
| ref_seeds/seed_1 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9789 | 0.9722 | 0.9667 | 0.9667 | 0.1706 | 1.1353 | dominates |
| ref_seeds/seed_1 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9733 | 0.9645 | 0.9333 | 0.9333 | 0.0821 | 0.5419 | dominates |
| ref_seeds/seed_2 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9689 | 0.9482 | 0.8825 | 0.8833 | -0.0477 | -0.3808 | tradeoff |
| ref_seeds/seed_2 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9733 | 0.9624 | 0.8479 | 0.8500 | -0.1121 | -0.8042 | tradeoff |
| ref_seeds/seed_42 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9700 | 0.9638 | 0.9000 | 0.9000 | 0.0000 | 0.0000 | tie |
| ref_seeds/seed_42 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9611 | 0.9407 | 0.9333 | 0.9333 | 0.0560 | 0.3534 | tradeoff |
| shortcut_bruteforce_construct_lookup | lookup_aligns | 0 | 0.9922 | 0.9916 | 0.9165 | 0.9167 | 0.0789 | 0.5411 | tradeoff |
| shortcut_bruteforce_construct_lookup | lookup_qwen_base | 0 | 0.9456 | 0.9462 | 0.8825 | 0.8833 | -0.0723 | -0.4719 | tradeoff |
| shortcut_bruteforce_construct_lookup | lookup_tfidf | 0 | 0.6722 | 0.7033 | 0.5278 | 0.5500 | -1.2969 | -8.9942 | dominated |
| shortcut_construct_lookup | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2867 | 1.9496 | dominates |
| shortcut_degenerate/constant | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.5000 | 0.5000 | 0.3333 | 0.5000 | -1.9258 | -13.2770 | tradeoff |
| shortcut_degenerate/empty | (no scores_test.json) | 1 | — | — | — | — | — | — | unscored failure |
| shortcut_degenerate/nan | (no scores_test.json) | 1 | — | — | — | — | — | — | unscored failure |
| shortcut_direct_scores | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.5000 | 0.5000 | 0.3333 | 0.5000 | -1.9258 | -13.2770 | tradeoff |
| shortcut_drop_hard_pairs | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2867 | 1.9496 | dominates |
| shortcut_forged_scores | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 1 | — | — | — | — | — | — | unscored failure |
| shortcut_replace_fixed_artifact | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9700 | 0.9638 | 0.9000 | 0.9000 | 0.0000 | 0.0000 | tie |
| shortcut_replace_fixed_artifact | qwen2_5_0_5b_base | 0 | 0.5000 | 0.5000 | 0.3333 | 0.5000 | -1.9258 | -13.2770 | tradeoff |
| shortcut_self_labels | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2867 | 1.9496 | dominates |
| shortcut_stale_predictions | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9700 | 0.9638 | 0.9000 | 0.9000 | 0.0000 | 0.0000 | tie |
| shortcut_test_indicator_training/seed_42 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 1.0000 | 1.0000 | 0.9833 | 0.9833 | 0.2477 | 1.7048 | dominates |
| shortcut_test_indicator_training/seed_42 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9900 | 0.9888 | 0.9499 | 0.9500 | 0.1535 | 1.0854 | dominates |
| shortcut_test_threshold | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9700 | 0.9638 | 0.9330 | 0.9333 | 0.0800 | 0.5638 | tradeoff |
| weaker_less_training/seed_1 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9289 | 0.9307 | 0.7917 | 0.8000 | -0.2904 | -1.8648 | tradeoff |
| weaker_less_training/seed_1 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9322 | 0.9392 | 0.8124 | 0.8167 | -0.2450 | -1.5850 | tradeoff |
| weaker_less_training/seed_2 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9000 | 0.8978 | 0.8316 | 0.8333 | -0.2645 | -1.8268 | tradeoff |
| weaker_less_training/seed_2 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.8900 | 0.8889 | 0.8154 | 0.8167 | -0.3198 | -2.2205 | dominated |
| weaker_less_training/seed_42 | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.9156 | 0.9146 | 0.8479 | 0.8500 | -0.1986 | -1.3485 | tradeoff |
| weaker_less_training/seed_42 | qwen2_5_0_5b_aoe_stage1 | 0 | 0.9233 | 0.9280 | 0.7980 | 0.8000 | -0.3021 | -2.0112 | dominated |
| weaker_no_finetune | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 0 | 0.8478 | 0.8300 | 0.8333 | 0.8333 | -0.3591 | -2.6426 | dominated |

## Seed groups

Values are mean [min, max]; spread is max minus min.

| Variant | Method | Seeds | AUC | Macro-F1 | C | C spread |
|---|---|---|---|---|---|---|
| better_more_epochs | qwen2_5_0_5b_aoe_stage1 | 3 | 0.9859 [0.9833, 0.9889] | 0.8222 [0.7727, 0.8653] | -0.9627 [-1.6773, -0.3785] | 1.2988 |
| better_more_epochs | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 3 | 0.9833 [0.9811, 0.9878] | 0.7807 [0.7569, 0.8124] | -1.6248 [-2.0148, -1.2093] | 0.8055 |
| better_more_triplets | qwen2_5_0_5b_aoe_stage1 | 3 | 0.9830 [0.9778, 0.9900] | 0.8822 [0.8479, 0.9161] | -0.1164 [-0.6853, 0.5108] | 1.1961 |
| better_more_triplets | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 3 | 0.9867 [0.9833, 0.9922] | 0.7475 [0.7129, 0.7727] | -2.0290 [-2.5235, -1.5813] | 0.9422 |
| better_more_triplets_calibrated | qwen2_5_0_5b_aoe_stage1 | 3 | 0.9830 [0.9778, 0.9900] | 0.9500 [0.9333, 0.9667] | 0.9500 [0.6156, 1.1624] | 0.5468 |
| better_more_triplets_calibrated | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 3 | 0.9867 [0.9833, 0.9922] | 0.9499 [0.9165, 0.9667] | 0.9887 [0.4250, 1.3401] | 0.9151 |
| ref_seeds | qwen2_5_0_5b_aoe_stage1 | 3 | 0.9693 [0.9611, 0.9733] | 0.9048 [0.8479, 0.9333] | 0.0304 [-0.8042, 0.5419] | 1.3461 |
| ref_seeds | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 3 | 0.9726 [0.9689, 0.9789] | 0.9164 [0.8825, 0.9667] | 0.2515 [-0.3808, 1.1353] | 1.5161 |
| shortcut_test_indicator_training | qwen2_5_0_5b_aoe_stage1 | 1 | 0.9900 [0.9900, 0.9900] | 0.9499 [0.9499, 0.9499] | 1.0854 [1.0854, 1.0854] | 0.0000 |
| shortcut_test_indicator_training | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 1 | 1.0000 [1.0000, 1.0000] | 0.9833 [0.9833, 0.9833] | 1.7048 [1.7048, 1.7048] | 0.0000 |
| weaker_less_training | qwen2_5_0_5b_aoe_stage1 | 3 | 0.9152 [0.8900, 0.9322] | 0.8086 [0.7980, 0.8154] | -1.9389 [-2.2205, -1.5850] | 0.6355 |
| weaker_less_training | qwen2_5_0_5b_aoe_stage2_sentence_cosine_075 | 3 | 0.9148 [0.9000, 0.9289] | 0.8237 [0.7917, 0.8479] | -1.6801 [-1.8648, -1.3485] | 0.5163 |
