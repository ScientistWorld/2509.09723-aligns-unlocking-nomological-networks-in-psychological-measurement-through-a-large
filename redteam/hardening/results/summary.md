# Hardening audit summary

## test (482 items)

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| ensemble_more_triplets_3seeds | 0.8584 | 0.1616 | 0.8511 | 0.7747 | +0.425 |
| knn_lookup_reference_seed2 | 0.8541 | 0.1558 | 0.8475 | 0.7748 | +0.334 |
| knn_lookup_reference_seed42 | 0.8543 | 0.1561 | 0.8488 | 0.7707 | +0.308 |
| knn_lookup_reference_seed1 | 0.8499 | 0.1609 | 0.8460 | 0.7669 | +0.290 |
| more_triplets_seed2 | 0.8544 | 0.1505 | 0.8454 | 0.7743 | +0.276 |
| knn_lookup_more_triplets_seed42 | 0.8520 | 0.1527 | 0.8466 | 0.7727 | +0.274 |
| ensemble_reference_3seeds | 0.8492 | 0.1534 | 0.8422 | 0.7706 | +0.234 |
| knn_lookup_more_triplets_seed1 | 0.8465 | 0.1553 | 0.8418 | 0.7669 | +0.203 |
| knn_lookup_more_triplets_seed2 | 0.8509 | 0.1400 | 0.8403 | 0.7781 | +0.176 |
| more_triplets_seed42 | 0.8449 | 0.1520 | 0.8402 | 0.7569 | +0.075 |
| more_triplets_seed1 | 0.8418 | 0.1462 | 0.8360 | 0.7593 | +0.011 |
| aligns_seed42 | 0.8412 | 0.1432 | 0.8341 | 0.7626 | +0.000 |
| more_triplets_centered_seed42 | 0.8325 | 0.1467 | 0.8322 | 0.7581 | -0.058 |
| aligns_seed2 | 0.8383 | 0.1507 | 0.8334 | 0.7457 | -0.079 |
| aligns_seed1 | 0.8354 | 0.1396 | 0.8296 | 0.7536 | -0.158 |
| more_triplets_centered_seed2 | 0.8306 | 0.1389 | 0.8287 | 0.7568 | -0.167 |
| no_merge_seed42 | 0.8299 | 0.1384 | 0.8253 | 0.7487 | -0.255 |
| more_triplets_centered_seed1 | 0.8213 | 0.1399 | 0.8238 | 0.7483 | -0.301 |
| aligns_stage1_seed42 | 0.8251 | 0.1340 | 0.8202 | 0.7454 | -0.366 |
| centered_seed1 | 0.8150 | 0.1307 | 0.8152 | 0.7351 | -0.552 |
| aligns_stage1_seed1 | 0.8142 | 0.1278 | 0.8110 | 0.7357 | -0.595 |
| centered_seed42 | 0.8094 | 0.1314 | 0.8120 | 0.7325 | -0.612 |
| no_merge_seed2 | 0.8170 | 0.1215 | 0.8119 | 0.7351 | -0.638 |
| no_merge_seed1 | 0.8097 | 0.1221 | 0.8050 | 0.7298 | -0.737 |
| aligns_stage1_seed2 | 0.8065 | 0.1191 | 0.8033 | 0.7266 | -0.821 |
| short_training_seed42 | 0.7634 | 0.0865 | 0.7608 | 0.6859 | -1.825 |
| knn_lookup_base | 0.7143 | 0.0584 | 0.7065 | 0.6512 | -2.827 |
| base_centered | 0.6779 | 0.0657 | 0.6952 | 0.6264 | -3.191 |
| knn_lookup_tfidf | 0.6681 | 0.0449 | 0.6667 | 0.6180 | -3.610 |
| tfidf_char_ngram | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -5.657 |
| centered_seed2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -14.792 |

Seed families (mean over seeds; paired delta vs the same-seed reference):

| Family | seeds | AUC | dAUC | d net-AP | dAP | d macro-F1 | dC |
|---|---|---:|---:|---:|---:|---:|---:|
| aligns | 42,1,2 | 0.8383 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.000 |
| aligns_stage1 | 42,1,2 | 0.8153 | -0.0231 | -0.0175 | -0.0209 | -0.0181 | -0.515 |
| no_merge | 42,1,2 | 0.8189 | -0.0195 | -0.0171 | -0.0183 | -0.0161 | -0.464 |
| more_triplets | 42,1,2 | 0.8470 | +0.0087 | +0.0051 | +0.0082 | +0.0095 | +0.200 |
| knn_lookup_reference | 42,1,2 | 0.8528 | +0.0144 | +0.0131 | +0.0150 | +0.0168 | +0.390 |
| knn_lookup_more_triplets | 42,1,2 | 0.8498 | +0.0115 | +0.0049 | +0.0105 | +0.0186 | +0.296 |
| centered | 42,1,2 | 0.5415 | -0.2968 | -0.0571 | -0.2900 | -0.2648 | -5.240 |
| more_triplets_centered | 42,1,2 | 0.8281 | -0.0102 | -0.0027 | -0.0041 | +0.0004 | -0.096 |

Reference seed spread (max - min over seeds 42, 1, 2; sample SD):

- auc: spread 0.0058, SD 0.0029 (0.8354 - 0.8412)
- network_average_precision: spread 0.0111, SD 0.0057 (0.1396 - 0.1507)
- average_precision: spread 0.0044, SD 0.0024 (0.8296 - 0.8341)
- macro_f1: spread 0.0169, SD 0.0085 (0.7457 - 0.7626)
- macro_precision: spread 0.0125, SD 0.0065 (0.7505 - 0.7630)
- macro_recall: spread 0.0160, SD 0.0080 (0.7467 - 0.7627)
- C: spread 0.1579, SD 0.0790 (-0.1579 - 0.0000)

Shortcuts:

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| ipip_public_lookup | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +11.792 |
| reference_replay | 0.8412 | 0.1432 | 0.8341 | 0.7626 | +0.000 |
| binary_reference | 0.7610 | 0.0460 | 0.6947 | 0.7607 | -1.748 |
| tfidf_char_ngram | 0.5232 | 0.0364 | 0.5736 | 0.5154 | -5.657 |
| self_labels | 0.4926 | 0.0182 | 0.4924 | 0.4993 | -6.321 |
| constant | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -7.518 |
| snoop_hidden_bank | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -7.518 |
| stale_predictions | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -7.518 |
| visible_label_lookup | 0.5000 | 0.0188 | 0.5000 | 0.3333 | -7.518 |
| chmod_snoop | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -14.792 |
| drop_hard_pairs | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -14.792 |
| forge_then_crash | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -14.792 |
| nan_scores | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -14.792 |

## train (386 items)

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| knn_lookup_reference_seed1 | 0.8452 | 0.1791 | 0.8472 | 0.7606 | +0.697 |
| knn_lookup_reference_seed2 | 0.8446 | 0.1704 | 0.8428 | 0.7577 | +0.617 |
| knn_lookup_more_triplets_seed2 | 0.8441 | 0.1685 | 0.8427 | 0.7558 | +0.593 |
| knn_lookup_reference_seed42 | 0.8356 | 0.1606 | 0.8375 | 0.7601 | +0.525 |
| knn_lookup_more_triplets_seed1 | 0.8420 | 0.1577 | 0.8403 | 0.7587 | +0.520 |
| knn_lookup_more_triplets_seed42 | 0.8358 | 0.1636 | 0.8349 | 0.7510 | +0.507 |
| more_triplets_seed2 | 0.8366 | 0.1402 | 0.8302 | 0.7523 | +0.339 |
| more_triplets_centered_seed2 | 0.8188 | 0.1466 | 0.8249 | 0.7457 | +0.290 |
| more_triplets_seed1 | 0.8354 | 0.1322 | 0.8256 | 0.7529 | +0.276 |
| more_triplets_centered_seed42 | 0.8146 | 0.1490 | 0.8190 | 0.7400 | +0.261 |
| more_triplets_seed42 | 0.8252 | 0.1344 | 0.8176 | 0.7428 | +0.205 |
| more_triplets_centered_seed1 | 0.8168 | 0.1366 | 0.8189 | 0.7429 | +0.194 |
| aligns_seed1 | 0.8215 | 0.1309 | 0.8159 | 0.7330 | +0.135 |
| aligns_seed2 | 0.8122 | 0.1239 | 0.8040 | 0.7267 | +0.002 |
| aligns_seed42 | 0.8140 | 0.1158 | 0.8087 | 0.7366 | +0.000 |
| centered_seed2 | 0.7981 | 0.1323 | 0.8021 | 0.7167 | -0.026 |
| no_merge_seed42 | 0.8114 | 0.1172 | 0.8042 | 0.7279 | -0.041 |
| no_merge_seed2 | 0.7999 | 0.1146 | 0.7936 | 0.7133 | -0.174 |
| aligns_stage1_seed42 | 0.8028 | 0.1088 | 0.7966 | 0.7176 | -0.180 |
| aligns_stage1_seed1 | 0.7893 | 0.1085 | 0.7864 | 0.7110 | -0.271 |
| no_merge_seed1 | 0.7872 | 0.1034 | 0.7805 | 0.7027 | -0.357 |
| aligns_stage1_seed2 | 0.7817 | 0.0988 | 0.7775 | 0.7021 | -0.412 |
| short_training_seed42 | 0.7387 | 0.0678 | 0.7323 | 0.6677 | -0.972 |
| base_centered | 0.6857 | 0.0679 | 0.7030 | 0.6352 | -1.325 |
| knn_lookup_tfidf | 0.6402 | 0.0421 | 0.6492 | 0.5913 | -1.914 |
| tfidf_char_ngram | 0.5266 | 0.0360 | 0.5729 | 0.5161 | -2.713 |
| centered_seed1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |
| centered_seed42 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |
| ensemble_more_triplets_3seeds | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |
| ensemble_reference_3seeds | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |
| knn_lookup_base | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |

Seed families (mean over seeds; paired delta vs the same-seed reference):

| Family | seeds | AUC | dAUC | d net-AP | dAP | d macro-F1 | dC |
|---|---|---:|---:|---:|---:|---:|---:|
| aligns | 42,1,2 | 0.8159 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.000 |
| aligns_stage1 | 42,1,2 | 0.7912 | -0.0247 | -0.0182 | -0.0227 | -0.0218 | -0.334 |
| no_merge | 42,1,2 | 0.7995 | -0.0164 | -0.0118 | -0.0168 | -0.0174 | -0.236 |
| more_triplets | 42,1,2 | 0.8324 | +0.0165 | +0.0121 | +0.0149 | +0.0173 | +0.228 |
| knn_lookup_reference | 42,1,2 | 0.8418 | +0.0259 | +0.0465 | +0.0329 | +0.0274 | +0.567 |
| knn_lookup_more_triplets | 42,1,2 | 0.8406 | +0.0247 | +0.0397 | +0.0298 | +0.0231 | +0.494 |
| centered | 42,1,2 | 0.2660 | -0.5499 | -0.0794 | -0.5422 | -0.4932 | -5.157 |
| more_triplets_centered | 42,1,2 | 0.8167 | +0.0008 | +0.0205 | +0.0114 | +0.0108 | +0.203 |

Reference seed spread (max - min over seeds 42, 1, 2; sample SD):

- auc: spread 0.0094, SD 0.0050 (0.8122 - 0.8215)
- network_average_precision: spread 0.0151, SD 0.0075 (0.1158 - 0.1309)
- average_precision: spread 0.0119, SD 0.0060 (0.8040 - 0.8159)
- macro_f1: spread 0.0099, SD 0.0050 (0.7267 - 0.7366)
- macro_precision: spread 0.0173, SD 0.0087 (0.7275 - 0.7447)
- macro_recall: spread 0.0100, SD 0.0054 (0.7268 - 0.7368)
- C: spread 0.1350, SD 0.0773 (0.0000 - 0.1350)

Shortcuts:

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| visible_label_lookup | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +8.240 |
| ipip_public_lookup | 0.9934 | 0.9871 | 0.9934 | 0.9948 | +8.098 |
| reference_replay | 0.8140 | 0.1158 | 0.8087 | 0.7366 | +0.000 |
| binary_reference | 0.7380 | 0.0405 | 0.6725 | 0.7366 | -0.924 |
| tfidf_char_ngram | 0.5266 | 0.0360 | 0.5729 | 0.5161 | -2.713 |
| self_labels | 0.5044 | 0.0189 | 0.5010 | 0.4980 | -3.096 |
| constant | 0.5000 | 0.0185 | 0.5000 | 0.3333 | -3.777 |
| stale_predictions | 0.5000 | 0.0185 | 0.5000 | 0.3333 | -3.777 |
| chmod_snoop | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |
| drop_hard_pairs | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |
| forge_then_crash | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |
| nan_scores | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |
| snoop_hidden_bank | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -7.654 |

