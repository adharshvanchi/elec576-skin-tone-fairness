# 5-minute poster talk (Dec 9, Gathertown)

About 650 words, which is about 5 minutes at a relaxed pace. Times are cumulative. **Bold** = point at the poster.

## 0:00 – Problem (Background, left column)
AI can now spot skin cancer in photos about as well as dermatologists [1]. But the photos these systems learn from are mostly of light skin [2]; in our training data, only 8.5% of images show the darkest skin types. Earlier studies found these models work worse on darker skin [3, 4], which in practice means later diagnoses for some patients.

Dermatologists grade skin on the Fitzpatrick scale, from type I, very light, to VI, very dark. Our measure is simple: how well the model separates malignant from benign tumors on types I–II, minus how well it does on V–VI. That difference is the **gap**.

## 0:45 – Question
Lots of fixes have been proposed, but they're rarely compared head-to-head on cleaned data with a test set from somewhere else. So our question was: **which cheap fix shrinks the gap the most, without losing more than 2 points of accuracy?** We fixed that rule before running anything.

## 1:15 – Setup (Experimentation, middle column, Fig. 2)
**Fig. 2.** We used Fitzpatrick17k-C, a cleaned version of a public dataset with duplicates and label errors removed: about eleven thousand photos of 114 conditions. We trained on photos from one atlas website and tested on a second website, like deploying at a new clinic.

The model is DINOv2, a modern pretrained vision transformer. It beat a ResNet-50 by about 8 points, and the bigger version wasn't any better, so we used the small one.

Then we added one fix at a time, **three seeds each**:
- **Color shift**: recolor training photos to simulate other skin tones. We checked that our skin-tone measure tracks dermatologists' labels on these photos.
- **Balanced sampling**: show rare skin-type groups as often as common ones.
- **Group DRO**: during training, give extra weight to whichever group is doing worst.

## 2:30 – First result (Fig. 1)
**Fig. 1.** The first surprise: the baseline showed **no measurable gap**. If anything it did slightly better on dark skin, but the confidence intervals all include zero. Adjusting for the different mix of diseases in each group didn't uncover a hidden gap either.

## 3:00 – Main result (Results, right column, Fig. 3)
**Fig. 3.** On the left, the gap for each method; zero means equal. On the right, overall accuracy. Two things:
1. The fixes are **free**: all three stay within half a point of baseline accuracy.
2. But they all **overshoot**. Each one raised dark-skin performance and slightly lowered light-skin performance, so the gap moved *past* zero. None of the changes is statistically significant, and **by our rule there is no winner**.

## 3:45 – Where the model looks (Fig. 4)
**Fig. 4.** Grad-CAM shows where the model finds evidence for "malignant". When it's right on light skin it looks at the lesion; when it's wrong, the evidence is scattered. On dark skin, even correct calls put less of their evidence on the lesion area, like this melanoma, where it's looking at surrounding skin. That's a weak signal, but worth watching: a right answer for the wrong reason can break at a new clinic.

## 4:20 – Conclusion
With cleaned data and a strong pretrained model, the gap from earlier work didn't reproduce, so the fixes had nothing to repair. **The takeaway: measure the gap on your own data before applying a fix**; applied blindly, a fairness fix can overshoot. For the final report, we plan to test on the DDI set, which is biopsy-confirmed and balanced across skin tones, if access comes through.

Thank you. Happy to take questions.

---

## Likely questions (short answers)
- **"So which fix should I use?"** None changed the gap significantly here. If you need one, balanced sampling: it never hurt and slightly improved overall accuracy.
- **"Why did earlier work find a gap?"** Possible reasons: uncleaned data with duplicates and label errors, weaker backbones, different test sets. We can't separate these with one dataset.
- **"Is the test set big enough?"** It has 79 dark-skin tumors. It rules out large changes in the gap (about ±0.08) but not small ones.
- **"Isn't recoloring just bad lighting?"** Partly. A color shift can't reproduce how a lesion's look changes on darker skin; generative methods try to [5].
- **"Why ROC-AUC?"** It measures how well the model ranks malignant above benign without choosing a cutoff, so we never tuned anything on test data.
