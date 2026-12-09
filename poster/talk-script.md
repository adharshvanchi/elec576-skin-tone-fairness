# Poster presentation: script, talking points, Q&A (Dec 9, Gathertown)

Format: **5 minutes presenting + 5 minutes questions.** The rubric deducts points for running over, so rehearse with a timer.

Files to upload (rebuild with `cd poster && ~/.local/bin/tectonic poster.tex`, then re-export):
- **Gathertown:** `poster/final/ELEC576_poster_Vanchinathan.png` as BOTH the "Image" and the "Preview Image" in mapmaker, then click **Save**, then walk to the poster and press `x` to confirm.
- **Canvas:** `poster/final/ELEC576_poster_Vanchinathan.pdf`.

---

## Part 1: Full 5-minute script

About 620 words: roughly 4.5 minutes at a normal pace, leaving about 30 seconds of slack. Times are cumulative. **Bold** = point at the poster.

### 0:00 – Hook and problem (left column, Background)
AI can now spot skin cancer in photos about as well as dermatologists. But the photos these systems learn from are mostly of light skin. In our training data, only 8.5% of images show the darkest skin types. Earlier studies found these models work worse on darker skin, and in practice that means later diagnoses for some patients.

Dermatologists grade skin on the **Fitzpatrick scale**, from type I, very light, to VI, very dark. Our measure is simple: how well the model separates malignant from benign tumors on types I–II, minus how well it does on V–VI. That difference is the **gap**. Zero means equal; positive means worse on dark skin.

### 0:45 – Question
Several cheap fixes have been proposed, but they're rarely compared head-to-head on cleaned data and a biopsy-confirmed test set. So our question was: **which cheap fix shrinks the gap the most, without losing more than 2 points of accuracy?** We fixed that rule before running any fix.

### 1:10 – Setup (middle column, Fig. 2)
**Fig. 2.** We trained on Fitzpatrick17k-C, a cleaned public dataset with duplicates and label errors removed: about 8,700 photos of 114 conditions. We tested on **DDI**, 656 photos from Stanford where every diagnosis was confirmed by biopsy, with about equal numbers from each skin-type group. DDI was never used for training or tuning.

The model is **DINOv2**, a modern pretrained vision transformer. On validation it beat a ResNet-50; a bigger DINOv2 was no better within noise and 2.6 times slower, so we used the small one.

Then we added **one fix at a time, three seeds each**:
- **Color shift:** recolor training photos to simulate other skin tones. We checked that the skin-tone measure tracks dermatologists' labels on our photos.
- **Balanced sampling:** show rare skin-type groups as often as common ones.
- **Group DRO:** during training, give extra weight to whichever group is doing worst.

### 2:20 – First result (Fig. 1)
**Fig. 1.** The two test sets tell different stories. On held-out photos like the training data, **there's no gap**. On biopsy-confirmed DDI, **every model is worse on dark skin**, and much worse overall. For our model, dark-skin performance is 0.57, close to chance, though with 48 dark-skin cancers the gap isn't statistically certain.

### 2:50 – Main result (right column, Fig. 3)
**Fig. 3.** On the left, the gap for each method; zero means equal. On the right, overall accuracy. Three things:
1. **Color shift backfired:** it made dark-skin performance significantly worse and widened the gap.
2. **Group DRO** cost more than 2 points of accuracy, so it's out by our rule.
3. **Balanced sampling** did no harm and slightly improved accuracy, but it left the gap exactly where it was.

So **no fix closed the gap**, and there's no winner.

### 3:40 – Why: disease mix
Why didn't any fix help? Look at which cancers each group has. **26 of DDI's 48 dark-skin cancers are mycosis fungoides**, a lymphoma that looks like a rash. The model scores those below chance. Take that one disease out, and dark-skin performance rises to 0.72, and the gap disappears. Where the same cancer appears on both skin types, like squamous cell carcinoma, performance is equal. None of our three fixes can add a disease the training data is missing.

### 4:15 – Where the model looks (Fig. 4)
**Fig. 4.** Grad-CAM shows where the model finds evidence for "malignant." When it's right, it looks at the lesion; when it's wrong, the evidence is scattered. The dark-skin misses here are exactly the rash-like cancers, mycosis fungoides and Kaposi sarcoma.

### 4:35 – Conclusion
To sum up: the gap is invisible on photos like the training data. On biopsy-confirmed hospital photos the model is worse on dark skin, mostly because of one rash-like cancer, and none of three cheap fixes closed it. The most popular one made it worse. **The takeaway: test a fairness fix on biopsy-confirmed data from your own setting before trusting it.**

Thank you. Happy to take questions.

---

## Part 2: Condensed talking points (glance card)

- **Problem:** skin-cancer AI is reported to work worse on dark skin; only **8.5%** of training photos are FST V–VI.
- **Metric:** gap = AUC(FST I–II) − AUC(FST V–VI), malignant vs. benign; **0 = equal, + = worse on dark skin**.
- **Question:** which cheap fix shrinks the gap most, losing ≤ 2 points of AUC? Rule fixed in advance.
- **Data:** train on **Fitzpatrick17k-C** (8,740 cleaned photos, one source site); test on **DDI** (656 biopsy-confirmed, Stanford, balanced skin types), never used for training or tuning.
- **Model:** **DINOv2 ViT-S/14**, chosen on validation; 3 seeds per setup; ~8 min per run on one RTX 4060.
- **Fixes:** color shift, balanced sampling, Group DRO, one at a time.
- **Finding 1, the test set matters:** internal test, no gap (−0.02); DDI, worse on dark skin (+0.05 [−0.06, +0.17]); dark-skin AUC **0.57**.
- **Finding 2, no fix works:**
  - Color shift: dark-skin AUC **−0.066, significant**; gap widens to +0.135.
  - Group DRO: **−3.3 pts** overall, not eligible.
  - Balanced sampling: ties the gap (0.0536 vs. 0.0540), keeps accuracy. **No winner.**
- **Finding 3, it's mostly one disease:** **26/48** dark-skin cancers are **mycosis fungoides**, AUC **0.44** (below chance). Without it, dark-skin AUC **0.72** and the gap reverses. Squamous cell carcinoma: **0.76 on both** skin types.
- **Fig. 4:** right answers look at the lesion; misses are scattered; dark-skin misses are rash-like cancers.
- **Takeaway:** test fairness fixes on biopsy-confirmed data from your own setting.

---

## Part 3: Questions to expect, with answers

### About the results
1. **"So which fix should I use?"**
   None closed the gap. If you must apply one, balanced sampling: it's the only one that did no harm, and it significantly improved overall accuracy on the internal test (+1.5 points).

2. **"Isn't the gap just one disease, not skin tone?"**
   Largely, and that's the point. Mycosis fungoides is 26 of 48 dark-skin cancers in DDI and scores below chance (AUC 0.44). Without it the gap reverses and dark-skin AUC goes from 0.57 to 0.72. Which diseases patients get differs by skin type, so a training set missing those diseases produces a skin-tone gap even if the model handles skin color fine.

3. **"Why did recoloring make things worse?"**
   A color shift changes the skin around the lesion, but it can't reproduce how a lesion itself looks on darker skin. Most of the harm fell on mycosis fungoides: without it, the color-shift gap is −0.05. The model may have learned color cues that don't hold on real dark-skin photos.

4. **"Why didn't Group DRO or balanced sampling help?"**
   They re-weight the data that's already there. If the training set has almost no rash-like cancers on dark skin, up-weighting can't create them. Group DRO also lowered accuracy for both skin groups.

5. **"Why is DDI so much harder than your internal test?"**
   Every DDI lesion was biopsied because it looked suspicious, so benign and malignant cases look alike. The training photos are textbook examples from dermatology websites. Every model lost 17–27 AUC points.

6. **"How often does the model actually catch a cancer?"**
   Rarely on DDI. Taking its top label, the baseline calls only 41 of 171 biopsy-confirmed cancers malignant, and 70 of them not a tumor at all. AUC hides this because it ignores the decision threshold. This model is not ready for clinical use.

7. **"What's new here?"**
   A head-to-head test of three cheap fixes on biopsy-confirmed data, with a decision rule fixed in advance. The gap is invisible on training-like photos, the most popular fix makes dark skin worse, and a per-diagnosis breakdown traces much of the gap to one rash-like cancer.

### About the method
8. **"Is the test set big enough?"**
   DDI has 48 dark-skin cancers, so confidence intervals on the gap are about ±0.11. It can detect large gaps and large changes, not small ones. "Not significant" isn't proof of "no gap."

9. **"Did you tune anything on DDI?"**
   No. Checkpoints were chosen on Fitzpatrick17k-C validation AUC; DDI was scored once afterwards. The winner rule was fixed before any fix was trained.

10. **"Why ROC-AUC and not accuracy?"**
    AUC measures how well the model ranks malignant above benign without choosing a cutoff, and it isn't affected by how many malignant vs. benign cases each skin group has.

11. **"How did you compute confidence intervals?"**
    1,000 bootstrap resamples of the test images, stratified by skin type and label, with all three seeds scored on the same resamples. Comparisons with the baseline are paired, on identical resamples, which removes most of the shared noise.

12. **"Why only compare types I–II and V–VI?"**
    It's the comparison used in prior work (Groh et al., Daneshjou et al.), and it shows the contrast most clearly. III–IV is still in training and in the overall AUC.

13. **"Why only part of Fitzpatrick17k-C?"**
    We used the images from one of its two source websites; the other site's images aren't used in this project. We also dropped images with no skin-type label.

14. **"Why DINOv2, and why the small one?"**
    On validation, DINOv2 beat ResNet-50 by 5–6 points. The bigger ViT-B was within noise of ViT-S, varied more between seeds, overfit in a few epochs, and was 2.6× slower.

15. **"Why three classes if you only score malignant vs. benign?"**
    Training on non-neoplastic, benign and malignant uses every image; scoring P(malignant) on tumors matches DDI, which only has biopsied tumors.

16. **"How reliable are the skin-type labels?"**
    Fitzpatrick17k-C labels were annotated from photos, which is a limitation. DDI's come from clinical records. Our skin-tone color measure (ITA) does track the labels, falling from +50° for type 1 to −30° for type 6.

17. **"What does Grad-CAM actually show?"**
    Which image regions pushed the model toward "malignant." It's an explanation of the model, not ground truth. With no lesion masks, we used the share of evidence in the image center as a proxy: correct calls are more centered (about 0.82–0.87) than misses (about 0.63–0.66), equally on both skin types. One seed only.

18. **"Any data quality problems?"**
    A late check found 2 internal-test images that are recolored or cropped copies of training images, none on dark skin. DDI has no overlap with the training data. We kept the official split and report it as a limitation.

18b. **"Hasn't someone else shown this?"**
   A concurrent MICCAI 2026 workshop paper ("When Fairness Transfer Backfires", FAIMI) found the same thing independently: in DDI, 54% of dark-skin cancers are mycosis fungoides, and Group DRO and reweighting don't fix the dark-skin drop. It used frozen foundation models, where dark skin scores below chance (0.37–0.45). We fine-tune, test recoloring too, use 3 seeds and a rule fixed in advance; our dark-skin AUC is 0.57. Their fix uses about 20 labeled examples per class from the deployment hospital, which we deliberately didn't do, since DDI is test-only. Their samples are as small as ours, so I'd call it corroboration, not proof.

### About next steps
19. **"What would you do next?"**
    Add rash-like cancers such as mycosis fungoides on dark skin to the training data and test whether that closes the gap. Also more seeds, lesion masks for Grad-CAM, and generative augmentation that changes the lesion, not just the skin.

20. **"What should clinicians take from this?"**
    A model that looks fair on data like its training set can still fail on dark skin in clinic, and a fairness fix can make it worse. Check performance on biopsy-confirmed data from your own patients, broken down by skin type *and* diagnosis.

21. **"Did you use AI tools?"** (if asked)
    Yes, Claude Code as a coding and writing assistant under my direction. I made the decisions, reviewed every result and output, and I'm responsible for the content. It's disclosed in the report.

### If you're short on time
Skip the Grad-CAM section (4:15) and go straight to the conclusion; it saves about 20 seconds.
