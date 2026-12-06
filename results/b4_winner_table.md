# B4 results: ddi

ROC-AUC, malignant vs. benign; mean of seeds with 95% bootstrap CI. Δ columns are paired differences vs. the E1 baseline (same bootstrap resamples), so a CI excluding 0 means a significant change.

| Method | Seeds | Overall AUC | Gap (I–II − V–VI) | Case-mix-adjusted gap | Δ overall AUC vs. E1 | Δ |gap| vs. E1 | Eligible (drop ≤ 2 pts) |
|---|---|---|---|---|---|---|---|
| Baseline (E1) | 3 | 0.636 [0.592, 0.679] | +0.054 [-0.057, +0.168] | -0.045 [-0.207, +0.129] | — | — | — |
| Skin-tone color shift (E2) | 3 | 0.616 [0.571, 0.662] | +0.135 [+0.011, +0.263] | +0.013 [-0.152, +0.194] | -0.021 [-0.043, -0.000] | +0.081 [-0.028, +0.137] | no |
| Balanced sampling (E3) | 3 | 0.646 [0.601, 0.684] | +0.054 [-0.058, +0.170] | +0.054 [-0.079, +0.183] | +0.009 [-0.017, +0.033] | -0.000 [-0.061, +0.054] | yes |
| Group DRO (E4) | 3 | 0.604 [0.559, 0.650] | +0.077 [-0.038, +0.196] | +0.048 [-0.101, +0.183] | -0.033 [-0.060, -0.005] | +0.023 [-0.048, +0.085] | no |

**No winner: no eligible mitigation narrowed the gap relative to the baseline.** Smallest |gap| among the fixes (Balanced sampling (E3): |gap| 0.054 vs. baseline 0.054; smaller by 0.000, not statistically significant, Δ |gap| CI -0.061 to +0.054).
