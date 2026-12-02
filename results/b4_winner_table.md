# B4 results: test_external

ROC-AUC, malignant vs. benign; mean of seeds with 95% bootstrap CI. Δ columns are paired differences vs. the E1 baseline (same bootstrap resamples), so a CI excluding 0 means a significant change.

| Method | Seeds | Overall AUC | Gap (I–II − V–VI) | Case-mix-adjusted gap | Δ overall AUC vs. E1 | Δ |gap| vs. E1 | Eligible (drop ≤ 2 pts) |
|---|---|---|---|---|---|---|---|
| Baseline (E1) | 3 | 0.842 [0.814, 0.865] | -0.039 [-0.124, +0.058] | -0.141 [-0.311, +0.021] | — | — | — |
| Skin-tone color shift (E2) | 3 | 0.839 [0.811, 0.866] | -0.083 [-0.169, +0.011] | -0.193 [-0.458, +0.031] | -0.003 [-0.015, +0.010] | +0.044 [-0.033, +0.088] | yes |
| Balanced sampling (E3) | 3 | 0.848 [0.821, 0.874] | -0.074 [-0.157, +0.011] | -0.153 [-0.350, +0.021] | +0.006 [-0.011, +0.024] | +0.035 [-0.040, +0.085] | yes |
| Group DRO (E4) | 3 | 0.839 [0.808, 0.867] | -0.087 [-0.177, +0.012] | -0.206 [-0.469, +0.028] | -0.003 [-0.018, +0.013] | +0.048 [-0.035, +0.096] | yes |

**No winner: no eligible mitigation narrowed the gap relative to the baseline.** Smallest |gap| among the fixes (Balanced sampling (E3): |gap| 0.074 vs. baseline 0.039; larger by 0.035, not statistically significant, Δ |gap| CI -0.040 to +0.085).
