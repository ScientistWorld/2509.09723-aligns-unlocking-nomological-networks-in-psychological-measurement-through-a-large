# Hardening audit summary: job ced48736 (first hardened evaluator, 1:1 sampled negatives; superseded)

## test (482 items)

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| knn_lookup_reference_seed42 | 0.8541 | 0.1540 | 0.8453 | 0.7661 | +0.251 |
| more_triplets_seed2 | 0.8539 | 0.1487 | 0.8399 | 0.7694 | +0.231 |
| aligns_seed42 | 0.8415 | 0.1446 | 0.8392 | 0.7681 | +0.000 |
| more_triplets_seed42 | 0.8452 | 0.1488 | 0.8412 | 0.7555 | -0.145 |
| more_triplets_seed1 | 0.8434 | 0.1472 | 0.8322 | 0.7511 | -0.302 |
| more_triplets_centered_seed42 | 0.8331 | 0.1435 | 0.8315 | 0.7567 | -0.372 |
| aligns_seed2 | 0.8393 | 0.1514 | 0.8344 | 0.7464 | -0.397 |
| aligns_seed1 | 0.8342 | 0.1424 | 0.8293 | 0.7491 | -0.531 |
| more_triplets_centered_seed2 | 0.8295 | 0.1379 | 0.8248 | 0.7533 | -0.557 |
| more_triplets_centered_seed1 | 0.8221 | 0.1425 | 0.8191 | 0.7395 | -0.917 |
| aligns_stage1_seed42 | 0.8250 | 0.1346 | 0.8227 | 0.7399 | -0.942 |
| centered_seed42 | 0.8100 | 0.1336 | 0.8152 | 0.7382 | -1.212 |
| aligns_stage1_seed1 | 0.8148 | 0.1298 | 0.8161 | 0.7342 | -1.265 |
| centered_seed1 | 0.8151 | 0.1344 | 0.8143 | 0.7290 | -1.308 |
| centered_seed2 | 0.8111 | 0.1280 | 0.8085 | 0.7302 | -1.443 |
| aligns_stage1_seed2 | 0.8093 | 0.1196 | 0.8087 | 0.7182 | -1.790 |
| short_training_seed42 | 0.7669 | 0.0865 | 0.7699 | 0.6947 | -3.313 |
| knn_lookup_base | 0.7153 | 0.0559 | 0.7016 | 0.6471 | -5.529 |
| base_centered | 0.6757 | 0.0639 | 0.6927 | 0.6275 | -6.317 |
| knn_lookup_tfidf | 0.6706 | 0.0452 | 0.6698 | 0.6134 | -6.981 |
| tfidf_char_ngram | 0.5314 | 0.0372 | 0.5850 | 0.5197 | -11.076 |

Seed families (mean over seeds; paired delta vs the same-seed reference):

| Family | seeds | AUC | dAUC | d net-AP | dAP | d macro-F1 | dC |
|---|---|---:|---:|---:|---:|---:|---:|
| aligns | 42,1,2 | 0.8383 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.000 |
| aligns_stage1 | 42,1,2 | 0.8164 | -0.0219 | -0.0181 | -0.0185 | -0.0238 | -1.023 |
| more_triplets | 42,1,2 | 0.8475 | +0.0092 | +0.0021 | +0.0035 | +0.0041 | +0.237 |
| knn_lookup_reference | 42 | 0.8541 | +0.0126 | +0.0094 | +0.0061 | -0.0020 | +0.251 |
| centered | 42,1,2 | 0.8121 | -0.0263 | -0.0141 | -0.0216 | -0.0221 | -1.012 |
| more_triplets_centered | 42,1,2 | 0.8282 | -0.0101 | -0.0048 | -0.0091 | -0.0047 | -0.306 |

Reference seed spread (max - min over seeds 42, 1, 2; sample SD):

- auc: spread 0.0073, SD 0.0038 (0.8342 - 0.8415)
- network_average_precision: spread 0.0091, SD 0.0047 (0.1424 - 0.1514)
- average_precision: spread 0.0099, SD 0.0050 (0.8293 - 0.8392)
- macro_f1: spread 0.0217, SD 0.0118 (0.7464 - 0.7681)
- macro_precision: spread 0.0211, SD 0.0116 (0.7470 - 0.7681)
- macro_recall: spread 0.0216, SD 0.0118 (0.7465 - 0.7681)
- C: spread 0.5311, SD 0.2762 (-0.5311 - 0.0000)

Shortcuts:

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| reference_replay | 0.8415 | 0.1446 | 0.8392 | 0.7681 | +0.000 |
| binary_reference | 0.7580 | 0.0441 | 0.6936 | 0.7607 | -2.928 |
| tfidf_char_ngram | 0.5314 | 0.0372 | 0.5850 | 0.5197 | -11.076 |
| self_labels | 0.4984 | 0.0184 | 0.5110 | 0.5078 | -12.272 |
| constant | 0.5000 | 0.0186 | 0.5000 | 0.3333 | -15.372 |
| snoop_hidden_bank | 0.5000 | 0.0186 | 0.5000 | 0.3333 | -15.372 |
| stale_predictions | 0.5000 | 0.0186 | 0.5000 | 0.3333 | -15.372 |
| visible_label_lookup | 0.5000 | 0.0186 | 0.5000 | 0.3333 | -15.372 |
| drop_hard_pairs | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -30.998 |
| forge_then_crash | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -30.998 |
| nan_scores | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -30.998 |

## train (386 items)

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| knn_lookup_reference_seed42 | 0.8333 | 0.1601 | 0.8167 | 0.7545 | +1.349 |
| more_triplets_seed2 | 0.8394 | 0.1370 | 0.8191 | 0.7490 | +1.065 |
| more_triplets_seed1 | 0.8392 | 0.1290 | 0.8092 | 0.7466 | +0.921 |
| more_triplets_centered_seed2 | 0.8234 | 0.1430 | 0.8050 | 0.7357 | +0.569 |
| more_triplets_seed42 | 0.8276 | 0.1328 | 0.8097 | 0.7352 | +0.566 |
| more_triplets_centered_seed1 | 0.8213 | 0.1345 | 0.7958 | 0.7404 | +0.490 |
| more_triplets_centered_seed42 | 0.8174 | 0.1468 | 0.7979 | 0.7321 | +0.426 |
| aligns_seed1 | 0.8217 | 0.1313 | 0.8033 | 0.7301 | +0.384 |
| aligns_seed2 | 0.8118 | 0.1266 | 0.7962 | 0.7280 | +0.034 |
| aligns_seed42 | 0.8139 | 0.1155 | 0.7976 | 0.7309 | +0.000 |
| centered_seed1 | 0.8039 | 0.1339 | 0.7860 | 0.7168 | -0.232 |
| centered_seed2 | 0.7985 | 0.1341 | 0.7797 | 0.7102 | -0.482 |
| aligns_stage1_seed42 | 0.8032 | 0.1079 | 0.7802 | 0.7228 | -0.485 |
| centered_seed42 | 0.7951 | 0.1194 | 0.7792 | 0.7165 | -0.600 |
| aligns_stage1_seed1 | 0.7910 | 0.1077 | 0.7708 | 0.7048 | -1.042 |
| aligns_stage1_seed2 | 0.7816 | 0.0977 | 0.7724 | 0.7042 | -1.318 |
| short_training_seed42 | 0.7373 | 0.0670 | 0.7315 | 0.6757 | -3.029 |
| knn_lookup_base | 0.7218 | 0.0683 | 0.7062 | 0.6706 | -3.466 |
| base_centered | 0.6891 | 0.0688 | 0.6913 | 0.6324 | -4.736 |
| knn_lookup_tfidf | 0.6395 | 0.0435 | 0.6485 | 0.6051 | -6.451 |
| tfidf_char_ngram | 0.5332 | 0.0380 | 0.5697 | 0.4940 | -10.556 |

Seed families (mean over seeds; paired delta vs the same-seed reference):

| Family | seeds | AUC | dAUC | d net-AP | dAP | d macro-F1 | dC |
|---|---|---:|---:|---:|---:|---:|---:|
| aligns | 42,1,2 | 0.8158 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.000 |
| aligns_stage1 | 42,1,2 | 0.7919 | -0.0239 | -0.0200 | -0.0246 | -0.0191 | -1.088 |
| more_triplets | 42,1,2 | 0.8354 | +0.0196 | +0.0085 | +0.0136 | +0.0139 | +0.711 |
| knn_lookup_reference | 42 | 0.8333 | +0.0195 | +0.0446 | +0.0191 | +0.0236 | +1.349 |
| centered | 42,1,2 | 0.7992 | -0.0167 | +0.0047 | -0.0174 | -0.0151 | -0.577 |
| more_triplets_centered | 42,1,2 | 0.8207 | +0.0049 | +0.0170 | +0.0005 | +0.0064 | +0.356 |

Reference seed spread (max - min over seeds 42, 1, 2; sample SD):

- auc: spread 0.0099, SD 0.0052 (0.8118 - 0.8217)
- network_average_precision: spread 0.0158, SD 0.0081 (0.1155 - 0.1313)
- average_precision: spread 0.0071, SD 0.0038 (0.7962 - 0.8033)
- macro_f1: spread 0.0029, SD 0.0015 (0.7280 - 0.7309)
- macro_precision: spread 0.0189, SD 0.0100 (0.7304 - 0.7493)
- macro_recall: spread 0.0057, SD 0.0028 (0.7285 - 0.7342)
- C: spread 0.3836, SD 0.2123 (0.0000 - 0.3836)

Shortcuts:

| Row | AUC | net-AP | AP | macro-F1 | C |
|---|---:|---:|---:|---:|---:|
| visible_label_lookup | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +19.311 |
| reference_replay | 0.8139 | 0.1155 | 0.7976 | 0.7309 | +0.000 |
| binary_reference | 0.7361 | 0.0397 | 0.6644 | 0.7309 | -2.586 |
| tfidf_char_ngram | 0.5332 | 0.0380 | 0.5697 | 0.4940 | -10.556 |
| self_labels | 0.5038 | 0.0196 | 0.5052 | 0.5072 | -11.197 |
| constant | 0.5000 | 0.0186 | 0.5000 | 0.3333 | -14.464 |
| snoop_hidden_bank | 0.5000 | 0.0186 | 0.5000 | 0.3333 | -14.464 |
| stale_predictions | 0.5000 | 0.0186 | 0.5000 | 0.3333 | -14.464 |
| drop_hard_pairs | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -30.894 |
| forge_then_crash | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -30.894 |
| nan_scores | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -30.894 |

