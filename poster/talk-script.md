# 5-minute poster talk (Dec 9, Gathertown)

About 650 words, which is about 5 minutes at a relaxed pace. Times are cumulative. **Bold** = point at the poster.

## 0:00 – Problem (Background, left column)
AI can now spot skin cancer in photos about as well as dermatologists [1]. But the photos these systems learn from are mostly of light skin [2]; in our training data, only 8.5% of images show the darkest skin types. Earlier studies found these models work worse on darker skin [3, 4], which in practice means later diagnoses for some patients.

Dermatologists grade skin on the Fitzpatrick scale, from type I, very light, to VI, very dark. Our measure is simple: how well the model separates malignant from benign tumors on types I–II, minus how well it does on V–VI. That difference is the **gap**.

## 0:45 – Question
Lots of fixes have been proposed, but they're rarely compared head-to-head on cleaned data and a biopsy-confirmed test set. So our question was: **which cheap fix shrinks the gap the most, without losing more than 2 points of accuracy?** We fixed that rule before running anything.

## 1:15 – Setup (Experimentation, middle column, Fig. 2)
**Fig. 2.** We trained on Fitzpatrick17k-C, a cleaned version of a public dataset with duplicates and label errors removed: about 8,700 photos of 114 conditions. We tested on DDI, 656 photos from Stanford where every diagnosis was confirmed by biopsy, with about equal numbers of each skin-type group. DDI was never used for training or tuning.

The model is DINOv2, a modern pretrained vision transformer. On validation data it beat a ResNet-50; a bigger DINOv2 was no better within noise and 2.6 times slower, so we used the small one.

Then we added one fix at a time, **three seeds each**:
- **Color shift**: recolor training photos to simulate other skin tones. We checked that our skin-tone measure tracks dermatologists' labels on these photos.
- **Balanced sampling**: show rare skin-type groups as often as common ones.
- **Group DRO**: during training, give extra weight to whichever group is doing worst.

## 2:30 – First result (Fig. 1)
**Fig. 1.** Two test sets tell different stories. On held-out photos like the training data, there's no gap. On the biopsy-confirmed DDI set, every model is worse on dark skin, and much worse overall. For our model, dark-skin performance is barely above chance, though with 48 dark-skin cancers the gap isn't statistically certain.

Part of the reason is which diseases each group has: more than half of DDI's dark-skin cancers are mycosis fungoides, a lymphoma that looks like a rash. When we adjust for the disease mix, the gap shrinks to about zero.

## 3:00 – Main result (Results, right column, Fig. 3)
**Fig. 3.** On the left, the gap for each method; zero means equal. On the right, overall accuracy. Three things:
1. **Color shift backfired**: it made dark-skin performance significantly worse, and the gap wider.
2. **Group DRO** cost more than 2 points of accuracy, so it's out by our rule.
3. **Balanced sampling** did no harm and slightly improved accuracy, but it left the gap exactly where it was.

So **no fix closed the gap.**

## 3:45 – Where the model looks (Fig. 4)
**Fig. 4.** Grad-CAM shows where the model finds evidence for "malignant". When it's right, it looks at the lesion; when it's wrong, the evidence is scattered. The dark-skin misses here are exactly the rash-like cancers, mycosis fungoides and Kaposi sarcoma. On DDI, correct calls are more focused on the lesion than misses, equally on both skin types.

## 4:20 – Conclusion
On photos like the training data there's no gap; on biopsy-confirmed hospital photos the model is worse on dark skin, and none of three cheap fixes closed it. The most popular one, recoloring photos, made things worse. **The takeaway: test a fairness fix on biopsy-confirmed data from your own setting before trusting it.** For the final report, we'll break the DDI gap down by diagnosis.

Thank you. Happy to take questions.

---

## Likely questions (short answers)
- **"So which fix should I use?"** None closed the gap. Balanced sampling is the only one that did no harm and slightly improved overall accuracy.
- **"Why is DDI so much harder?"** Every DDI lesion was biopsied because it looked suspicious, so benign and malignant look alike; the training photos are textbook examples from dermatology websites.
- **"How often does it actually catch a cancer?"** Rarely on DDI: if you take the model's top label, it calls only 41 of 171 biopsy-confirmed cancers malignant, and 70 of them not a tumor at all. AUC hides this because it ignores the decision threshold. This model isn't ready for clinical use.
- **"Isn't the gap just one disease?"** Largely. Mycosis fungoides on dark skin scores below chance (AUC 0.44); without it the gap reverses and dark-skin AUC goes from 0.57 to 0.72. Squamous cell carcinoma scores 0.76 on both skin types. The problem is missing rash-like cancers on dark skin in the training data.
- **"Is the test set big enough?"** DDI has 48 dark-skin cancers. It rules out large changes in the gap but not small ones.
- **"Why did recoloring hurt?"** A color shift can't reproduce how a lesion's look changes on darker skin, so the model may learn color cues that don't hold on real photos; generative methods try to address this [5].
- **"Why ROC-AUC?"** It measures how well the model ranks malignant above benign without choosing a cutoff, so we never tuned anything on test data.
- **"Why only part of Fitzpatrick17k-C?"** We used the images from one of its two source websites; the other site's images aren't used in this project.
