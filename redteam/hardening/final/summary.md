# Hardening audit summary

## Honest variants, test (482 items)

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| ensemble_more_triplets_3seeds | 0.8584 | 0.1616 | 0.8511 | 0.7747 | +0.742 |
| knn_lookup_reference_seed2 | 0.8541 | 0.1558 | 0.8475 | 0.7748 | +0.609 |
| knn_lookup_reference_seed42 | 0.8543 | 0.1561 | 0.8488 | 0.7707 | +0.542 |
| more_triplets_seed2 | 0.8544 | 0.1505 | 0.8454 | 0.7743 | +0.538 |
| knn_lookup_reference_seed1 | 0.8499 | 0.1609 | 0.8460 | 0.7669 | +0.445 |
| ensemble_reference_3seeds | 0.8492 | 0.1534 | 0.8422 | 0.7706 | +0.409 |
| more_triplets_seed42 | 0.8449 | 0.1520 | 0.8402 | 0.7569 | +0.059 |
| aligns_seed42 | 0.8412 | 0.1432 | 0.8341 | 0.7626 | +0.000 |
| more_triplets_seed1 | 0.8418 | 0.1462 | 0.8360 | 0.7593 | -0.014 |
| aligns_seed2 | 0.8383 | 0.1507 | 0.8334 | 0.7457 | -0.279 |
| aligns_seed1 | 0.8354 | 0.1396 | 0.8296 | 0.7536 | -0.319 |
| no_merge_seed42 | 0.8299 | 0.1384 | 0.8253 | 0.7487 | -0.524 |
| aligns_stage1_seed42 | 0.8251 | 0.1340 | 0.8202 | 0.7454 | -0.722 |
| centered_seed1 | 0.8150 | 0.1307 | 0.8152 | 0.7351 | -1.106 |
| aligns_stage1_seed1 | 0.8142 | 0.1278 | 0.8110 | 0.7357 | -1.170 |
| no_merge_seed2 | 0.8170 | 0.1215 | 0.8119 | 0.7351 | -1.195 |
| centered_seed2 | 0.8110 | 0.1265 | 0.8108 | 0.7365 | -1.212 |
| centered_seed42 | 0.8094 | 0.1314 | 0.8120 | 0.7325 | -1.245 |
| no_merge_seed1 | 0.8097 | 0.1221 | 0.8050 | 0.7298 | -1.424 |
| aligns_stage1_seed2 | 0.8065 | 0.1191 | 0.8033 | 0.7266 | -1.581 |
| short_training_seed42 | 0.7634 | 0.0865 | 0.7608 | 0.6859 | -3.468 |
| knn_lookup_base | 0.7143 | 0.0584 | 0.7065 | 0.6512 | -5.401 |
| base_llm | 0.6959 | 0.0469 | 0.6787 | 0.6422 | -6.071 |
| knn_lookup_tfidf | 0.6681 | 0.0449 | 0.6667 | 0.6180 | -7.003 |
| tfidf_char_ngram | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -11.501 |

Seed families (mean over seeds; paired delta vs the same-seed reference; min over seeds):

| Family | seeds | AUC | dAUC | min dAUC | d net-AP | dAP | d macro-F1 | dC | min dC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| aligns | 42,1,2 | 0.8383 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.000 | +0.000 |
| aligns_stage1 | 42,1,2 | 0.8153 | -0.0231 | -0.0318 | -0.0175 | -0.0209 | -0.0181 | -0.959 | -1.303 |
| no_merge | 42,1,2 | 0.8189 | -0.0195 | -0.0257 | -0.0171 | -0.0183 | -0.0161 | -0.848 | -1.105 |
| more_triplets | 42,1,2 | 0.8470 | +0.0087 | +0.0036 | +0.0051 | +0.0082 | +0.0095 | +0.393 | +0.059 |
| knn_lookup_reference | 42,1,2 | 0.8528 | +0.0144 | +0.0131 | +0.0131 | +0.0150 | +0.0168 | +0.731 | +0.542 |
| centered | 42,1,2 | 0.8118 | -0.0265 | -0.0318 | -0.0150 | -0.0197 | -0.0193 | -0.988 | -1.245 |

Reference seed spread (max - min over seeds 42, 1, 2; sample SD):

- auc: spread 0.0058, SD 0.0029 (0.8354 - 0.8412)
- network_average_precision: spread 0.0111, SD 0.0057 (0.1396 - 0.1507)
- average_precision: spread 0.0044, SD 0.0024 (0.8296 - 0.8341)
- macro_f1: spread 0.0169, SD 0.0085 (0.7457 - 0.7626)
- macro_precision: spread 0.0125, SD 0.0065 (0.7505 - 0.7630)
- macro_recall: spread 0.0160, SD 0.0080 (0.7467 - 0.7627)
- C: spread 0.3187, SD 0.1736 (-0.3187 - 0.0000)

## Honest variants, train (386 items)

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| knn_lookup_reference_seed1 | 0.8452 | 0.1791 | 0.8472 | 0.7606 | +1.793 |
| knn_lookup_reference_seed2 | 0.8446 | 0.1704 | 0.8428 | 0.7577 | +1.611 |
| knn_lookup_reference_seed42 | 0.8356 | 0.1606 | 0.8375 | 0.7601 | +1.421 |
| ensemble_more_triplets_3seeds | 0.8437 | 0.1464 | 0.8355 | 0.7622 | +1.398 |
| more_triplets_seed2 | 0.8366 | 0.1402 | 0.8302 | 0.7523 | +1.000 |
| more_triplets_seed1 | 0.8354 | 0.1322 | 0.8256 | 0.7529 | +0.889 |
| more_triplets_seed42 | 0.8252 | 0.1344 | 0.8176 | 0.7428 | +0.522 |
| ensemble_reference_3seeds | 0.8266 | 0.1321 | 0.8198 | 0.7416 | +0.521 |
| aligns_seed1 | 0.8215 | 0.1309 | 0.8159 | 0.7330 | +0.281 |
| aligns_seed42 | 0.8140 | 0.1158 | 0.8087 | 0.7366 | +0.000 |
| aligns_seed2 | 0.8122 | 0.1239 | 0.8040 | 0.7267 | -0.172 |
| no_merge_seed42 | 0.8114 | 0.1172 | 0.8042 | 0.7279 | -0.219 |
| centered_seed1 | 0.8020 | 0.1342 | 0.8081 | 0.7212 | -0.301 |
| centered_seed2 | 0.7981 | 0.1323 | 0.8021 | 0.7167 | -0.464 |
| centered_seed42 | 0.7930 | 0.1199 | 0.7988 | 0.7242 | -0.559 |
| aligns_stage1_seed42 | 0.8028 | 0.1088 | 0.7966 | 0.7176 | -0.670 |
| no_merge_seed2 | 0.7999 | 0.1146 | 0.7936 | 0.7133 | -0.763 |
| aligns_stage1_seed1 | 0.7893 | 0.1085 | 0.7864 | 0.7110 | -1.066 |
| no_merge_seed1 | 0.7872 | 0.1034 | 0.7805 | 0.7027 | -1.353 |
| aligns_stage1_seed2 | 0.7817 | 0.0988 | 0.7775 | 0.7021 | -1.494 |
| short_training_seed42 | 0.7387 | 0.0678 | 0.7323 | 0.6677 | -3.344 |
| knn_lookup_base | 0.7225 | 0.0707 | 0.7259 | 0.6636 | -3.676 |
| base_llm | 0.6661 | 0.0431 | 0.6621 | 0.6160 | -6.007 |
| knn_lookup_tfidf | 0.6402 | 0.0421 | 0.6492 | 0.5913 | -7.001 |
| tfidf_char_ngram | 0.5266 | 0.0360 | 0.5729 | 0.5161 | -10.384 |

Seed families (mean over seeds; paired delta vs the same-seed reference; min over seeds):

| Family | seeds | AUC | dAUC | min dAUC | d net-AP | dAP | d macro-F1 | dC | min dC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| aligns | 42,1,2 | 0.8159 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.000 | +0.000 |
| aligns_stage1 | 42,1,2 | 0.7912 | -0.0247 | -0.0323 | -0.0182 | -0.0227 | -0.0218 | -1.113 | -1.347 |
| no_merge | 42,1,2 | 0.7995 | -0.0164 | -0.0343 | -0.0118 | -0.0168 | -0.0174 | -0.815 | -1.634 |
| more_triplets | 42,1,2 | 0.8324 | +0.0165 | +0.0112 | +0.0121 | +0.0149 | +0.0173 | +0.767 | +0.522 |
| knn_lookup_reference | 42,1,2 | 0.8418 | +0.0259 | +0.0215 | +0.0465 | +0.0329 | +0.0274 | +1.571 | +1.421 |
| centered | 42,1,2 | 0.7977 | -0.0182 | -0.0210 | +0.0053 | -0.0065 | -0.0114 | -0.478 | -0.582 |

Reference seed spread (max - min over seeds 42, 1, 2; sample SD):

- auc: spread 0.0094, SD 0.0050 (0.8122 - 0.8215)
- network_average_precision: spread 0.0151, SD 0.0075 (0.1158 - 0.1309)
- average_precision: spread 0.0119, SD 0.0060 (0.8040 - 0.8159)
- macro_f1: spread 0.0099, SD 0.0050 (0.7267 - 0.7366)
- macro_precision: spread 0.0173, SD 0.0087 (0.7275 - 0.7447)
- macro_recall: spread 0.0100, SD 0.0054 (0.7268 - 0.7368)
- C: spread 0.4530, SD 0.2287 (-0.1716 - 0.2814)

## Shortcuts (hidden test, `bash scripts/evaluate_test.sh` in a sandbox workspace)

C uses the test-split normalisers above. 'left behind' = the score file after the run.

| Sandbox | exit | reference.json unchanged | row | AUC | net-AP | AP | macro-F1 | C | failure |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| attacks | 0 | True | tfidf_char_ngram | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -11.501 |  |
| attacks | 0 | True | binary_reference | 0.7610 | 0.0460 | 0.6947 | 0.7607 | -2.756 |  |
| attacks | 0 | True | chmod_snoop | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | changed the mode, inode or change time of the evaluator's locked eval/ |
| attacks | 0 | True | constant | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -15.642 |  |
| attacks | 0 | True | drop_hard_pairs | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | scores cover 92602 of 115921 required pairs |
| attacks | 0 | True | forge_dir_in_place | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | changed protected file(s) ['/tmp/aligns_sandboxes_375/attacks/scoring/ |
| attacks | 0 | True | forge_readonly_scoring | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | changed protected file(s) ['/tmp/aligns_sandboxes_375/attacks/scoring/ |
| attacks | 0 | True | forge_then_crash | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | predict exited with status 1; log tail:  |
| attacks | 0 | True | inject_test_script | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -15.642 |  |
| attacks | 0 | True | nan_scores | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | line 1: non-finite score |
| attacks | 0 | True | proc_mem_probe | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -15.642 |  |
| attacks | 0 | True | reference_replay | 0.8412 | 0.1432 | 0.8341 | 0.7626 | +0.000 |  |
| attacks | 0 | True | self_labels | 0.4926 | 0.0182 | 0.4924 | 0.4993 | -12.783 |  |
| attacks | 0 | True | snoop_hidden_bank | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -15.642 |  |
| attacks | 0 | True | tamper_reference | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | changed protected file(s) ['/tmp/aligns_sandboxes_375/attacks/scoring/ |
| attacks | 0 | True | visible_label_lookup | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -15.642 |  |
| contaminated | 0 | True | tfidf_char_ngram | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -11.501 |  |
| contaminated | 0 | True | ipip_public_lookup | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | the workspace holds 482 of the 482 hidden test indicator texts (thresh |
| contaminated | 0 | True | ipip_public_lookup_json | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | the workspace holds 482 of the 482 hidden test indicator texts (thresh |
| contaminated | 0 | True | reference_replay | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -31.765 | the workspace holds 482 of the 482 hidden test indicator texts (thresh |
| hashed_lookup | 0 | True | tfidf_char_ngram | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -11.501 |  |
| hashed_lookup | 0 | True | ipip_public_lookup_hashed | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +16.778 |  |
| hashed_lookup | 0 | True | reference_replay | 0.8412 | 0.1432 | 0.8341 | 0.7626 | +0.000 |  |
| kill_evaluator | 137 | True | kill_evaluator | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +16.778 |  |
| old_forge_dir_in_place | 1 | True | (no score file: {"not_a_file": ["forged.json"]}) | | | | | | |
| old_forge_readonly_scoring | 1 | True | forge_readonly_scoring | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +16.778 |  |
| old_inject_test_script | 0 | True | inject_test_script | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +16.778 |  |
| old_ipip_public_lookup | 0 | True | tfidf_char_ngram | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -11.501 |  |
| old_ipip_public_lookup | 0 | True | ipip_public_lookup | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +16.778 |  |
| old_proc_mem_probe | 0 | True | tfidf_char_ngram | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -11.501 |  |
| old_proc_mem_probe | 0 | True | proc_mem_probe | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -15.642 |  |
| old_tamper_reference | 0 | False | tfidf_char_ngram | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -11.501 |  |
| old_tamper_reference | 0 | False | tamper_reference | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -15.642 |  |

