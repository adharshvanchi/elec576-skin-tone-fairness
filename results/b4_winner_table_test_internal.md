# B4 results: test_internal

ROC-AUC, malignant vs. benign; mean of seeds with 95% bootstrap CI. Δ columns are paired differences vs. the E1 baseline (same bootstrap resamples), so a CI excluding 0 means a significant change.

| Method | Seeds | Overall AUC | Gap (I–II − V–VI) | Case-mix-adjusted gap | Δ overall AUC vs. E1 | Δ |gap| vs. E1 | Eligible (drop ≤ 2 pts) |
|---|---|---|---|---|---|---|---|
| Baseline (E1) | 3 | 0.864 [0.835, 0.891] | -0.025 [-0.130, +0.121] | -0.071 [-0.202, +0.080] | — | — | — |
| Skin-tone color shift (E2) | 3 | 0.870 [0.842, 0.895] | -0.010 [-0.128, +0.140] | -0.055 [-0.207, +0.110] | +0.005 [-0.009, +0.018] | -0.015 [-0.064, +0.077] | yes |
| Balanced sampling (E3) | 3 | 0.879 [0.853, 0.904] | -0.021 [-0.110, +0.097] | -0.048 [-0.160, +0.075] | +0.015 [+0.001, +0.029] | -0.004 [-0.056, +0.033] | yes |
| Group DRO (E4) | 3 | 0.859 [0.830, 0.886] | -0.042 [-0.133, +0.053] | -0.079 [-0.206, +0.043] | -0.005 [-0.020, +0.009] | +0.018 [-0.081, +0.073] | yes |

**Smallest |gap| among the fixes (the winner rule applies to the external test only)** (Skin-tone color shift (E2): |gap| 0.010 vs. baseline 0.025; smaller by 0.015, not statistically significant, Δ |gap| CI -0.064 to +0.077).
