# DDI skin-tone gap by diagnosis (malignant vs. benign ROC-AUC)

Evaluation only. Mean of 3 seeds; 95% bootstrap CIs (1,000 resamples, stratified by skin group and label). Per-image DDI data are not redistributed; this file holds aggregates only.

## 1. Each cancer family vs. all benign tumors of the same skin group (baseline E1)

| Malignant family | n (I–II / V–VI) | AUC FST I–II | AUC FST V–VI |
|---|---|---|---|
| Mycosis fungoides | 3 / 26 | — (n=3) | 0.44 [0.35, 0.53] |
| Squamous cell carcinoma | 21 / 9 | 0.76 [0.66, 0.84] | 0.76 [0.54, 0.93] |
| Melanoma | 7 / 7 | 0.57 [0.38, 0.74] | 0.70 [0.51, 0.86] |
| Basal cell carcinoma | 14 / 0 | 0.57 [0.44, 0.69] | — (n=0) |
| Other malignant | 4 / 6 | — (n=4) | 0.68 [0.42, 0.92] |

Benign tumors: 159 (I–II) / 159 (V–VI). Families with fewer than 5 cases in a group are not scored.

## 2. Gap with and without mycosis fungoides, every method

| Method | Gap, all cancers | Gap without mycosis fungoides | AUC V–VI without MF |
|---|---|---|---|
| Baseline (E1) | +0.054 [-0.054, +0.169] | -0.084 [-0.226, +0.053] | 0.720 [0.601, 0.830] |
| Color shift (E2) | +0.135 [+0.005, +0.251] | -0.052 [-0.192, +0.083] | 0.705 [0.589, 0.815] |
| Balanced sampling (E3) | +0.054 [-0.066, +0.169] | -0.096 [-0.227, +0.031] | 0.736 [0.621, 0.835] |
| Group DRO (E4) | +0.077 [-0.047, +0.207] | -0.040 [-0.177, +0.102] | 0.645 [0.534, 0.747] |
