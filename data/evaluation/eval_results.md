# CopyShield AI — Research Evaluation Results

- **Dataset version:** `copyshield-eval-v1` (synthetic benchmark)
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (local CPU)
- **Screening threshold:** `>= 31.0` (above Low Risk 0–30 band)
- **Hybrid weights:** `0.6` semantic / `0.4` exact
- **Test cases:** 16

| Method | Precision | Recall | F1 | FP | FN | Avg Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact Matching Alone | 1.000 | 0.333 | 0.500 | 0 | 6 | 3.33 |
| Semantic Matching Alone | 1.000 | 1.000 | 1.000 | 0 | 0 | 22.69 |
| Hybrid Matching | 1.000 | 0.889 | 0.941 | 0 | 1 | 26.82 |

## Per-Case Breakdown

| ID | Category | Expected | Exact | Semantic | Hybrid | Hybrid Band |
| --- | --- | --- | ---: | ---: | ---: | --- |
| tc_01 | verbatim_copied | Similar | 87.5 | 98.1 | 93.9 | High Risk |
| tc_02 | verbatim_copied | Similar | 100.0 | 100.0 | 100.0 | High Risk |
| tc_03 | verbatim_copied | Similar | 92.7 | 93.1 | 92.9 | High Risk |
| tc_04 | lightly_paraphrased | Similar | 15.4 | 93.4 | 62.2 | Medium Risk |
| tc_05 | lightly_paraphrased | Similar | 14.3 | 85.3 | 56.9 | Medium Risk |
| tc_06 | lightly_paraphrased | Similar | 0.0 | 93.1 | 55.9 | Medium Risk |
| tc_07 | heavily_paraphrased | Similar | 0.0 | 70.8 | 42.5 | Medium Risk |
| tc_08 | heavily_paraphrased | Similar | 0.0 | 61.5 | 36.9 | Medium Risk |
| tc_09 | heavily_paraphrased | Similar | 0.0 | 47.3 | 28.4 | Low Risk |
| tc_10 | similar_topic_independent | Independent | 0.0 | 23.8 | 14.3 | Low Risk |
| tc_11 | similar_topic_independent | Independent | 0.0 | 22.1 | 13.2 | Low Risk |
| tc_12 | similar_topic_independent | Independent | 0.0 | 20.9 | 12.5 | Low Risk |
| tc_13 | original_text | Independent | 0.0 | 22.9 | 13.8 | Low Risk |
| tc_14 | original_text | Independent | 0.0 | 10.5 | 6.3 | Low Risk |
| tc_15 | unrelated_text | Independent | 0.0 | 12.6 | 7.6 | Low Risk |
| tc_16 | unrelated_text | Independent | 0.0 | 12.0 | 7.2 | Low Risk |
