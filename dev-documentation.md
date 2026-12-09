# Development documentation: what was done, why, and what to say about it

**Project:** Closing the skin-tone gap in AI skin-lesion triage (ELEC 576, Ramadharsh Vanchinathan)
**Covers:** buckets B0–B7 (Nov 24 – Dec 6, 2026). Updated at each bucket checkpoint.

This document is the narrative companion to `dev-plan.md`, which holds the charter, the decision log and the schedule. Each bucket section answers three questions: **what happened**, **why it was done that way**, and **what you need to know for the poster and presentation**. A glossary of terms for non-specialist listeners is at the end.

---

## The project in four sentences (abstract material)

AI models that flag skin cancer from photos have been reported to work worse on darker skin, because they are trained mostly on images of light skin. This project asks which **low-cost fix** best closes that gap: recoloring training images to simulate other skin tones, sampling training images so every skin-tone group is equally represented, or a training objective (Group DRO) that focuses on the worst-served group. Models are trained on 8,740 cleaned clinical photos (Fitzpatrick17k-C) and tested on DDI, 656 biopsy-confirmed photos from Stanford, balanced across Fitzpatrick skin types. On DDI every model is worse on dark skin (not significant for the chosen model), **none of the fixes closes the gap, and recoloring photos makes dark-skin performance significantly worse**; much of the raw gap reflects different diseases in each group.

---

## B0: Project charter (Nov 24)

### What happened
We wrote a one-page charter (`dev-plan.md` §0) that fixes the question, the audience, the success metric, the datasets and the working process before any code was written.

| Item | Decision |
|---|---|
| Core question | Which low-cost mitigation most shrinks the skin-tone gap? |
| Mitigations | Skin-tone color augmentation, balanced sampling, Group DRO |
| Winner metric | Smallest **absolute** gap in ROC-AUC between Fitzpatrick I–II and V–VI, as long as overall ROC-AUC drops no more than 2 points vs. baseline (absolute value added Dec 2) |
| Training data | Fitzpatrick17k-C (cleaned Fitzpatrick17k) |
| External test | DDI (Stanford); arrived Dec 6 |
| Audience | Clinicians and health-equity researchers |
| Demo | Minimal, built last, first thing cut |

### Why
- **The rubric rewards a clear gap in the literature** (Background/Motivation, 30 of 100 poster points). Published work documents the disparity (Groh et al. 2021; Daneshjou et al. 2022), but no one has compared cheap fixes side by side on modern pretrained models with an external test set. That gap is the project's claim to novelty.
- **A winner rule written in advance** prevents choosing the metric after seeing results. The 2-point accuracy limit stops a "fix" from winning by making the model equally bad for everyone.
- **Cleaned data** (F17k-C) because the original Fitzpatrick17k contains duplicates and mislabeled images (Abhishek et al. 2024), which inflate scores and can leak test images into training.

### For the presentation
- The winner rule is your strongest answer to "how did you decide which method is best?". It was fixed before any results existed.
- Say "low-cost" deliberately: all three fixes need no new data and no extra model, which is what makes them relevant to under-resourced clinics.

---

## B1: Repository and environment (Nov 24 – Dec 1)

### What happened
1. **Repository setup:** folder layout, `README.md`, `requirements.txt`, `.gitignore`, and `scripts/check_env.py`, a script that checks the GPU and times one training step for each candidate model.
2. **Security fix (Dec 1):** the course rubric file, which contains a shared Gathertown password, had been committed to GitHub by mistake, and `.gitignore` was missing. We recreated `.gitignore`, removed the file from tracking (kept locally for rubric checks), **rewrote git history** to remove it from every past commit, and force-pushed. A later bug, where the `data/` ignore rule also hid `src/data/`, was fixed in B2.
3. **Environment check on the RTX 4060** (Dec 1), all checks passed:

| Model | Training speed (batch 32, 224 px, mixed precision) | Peak GPU memory |
|---|---|---|
| ResNet-50 | 326 images/s | 1.8 GB |
| DINOv2 ViT-S/14 | 329 images/s | 1.95 GB |
| DINOv2 ViT-B/14 | 113 images/s | 4.4 GB |

4. **Two surprises:** the machine runs Ubuntu 22.04 with Python 3.10 (the plan assumed 24.04 and 3.12; the code supports 3.10+, so we kept it), and ROS 2 settings in `~/.bashrc` leaked into the Python environment. The project's virtual environment now switches them off on activation.
5. Exact package versions are pinned in `requirements-lock.txt` (PyTorch 2.14.1 with CUDA 13.0).

### Why
- The design requirement R6 says every run must fit in 8 GB and finish in hours. Measuring before building meant every later choice (batch size, which models to try) rested on numbers, not guesses.
- Pinned versions make the results reproducible, which the report's Code Availability section depends on.
- The history rewrite was necessary because the repository must be public by Dec 15 for the report link; deleting a file normally leaves it in history.

### For the presentation
- One line is enough: "All experiments ran on a single consumer GPU (RTX 4060, 8 GB); a full training run takes about 8 minutes." This supports the "low-cost" framing: a small clinic or research group could reproduce it.
- The security fix and environment issues are process details for the report's methods or not at all; they don't belong on the poster.

---

## B2: Data pipeline (Dec 1–2; re-checked Dec 6)

### What happened
1. **Metadata:** downloaded the official F17k-C table (11,394 images) and verified it byte-for-byte against the Zenodo release (matching checksum).
2. **Images:** 79% of the original image links are dead; all 25 sampled returned "404 not found". The F17k-C authors publish all 16,577 images as one archive, which you downloaded in a browser because Zenodo was blocking this machine. Every image used was found and opens correctly (`results/image_check.json`).
3. **Labels:** F17k-C labels every image as **non-neoplastic** (rashes, inflammation), **benign** tumor or **malignant** tumor.
4. **Which images are used:** F17k-C's photos come from two dermatology websites. We use only the images from one of them (DermaAmin); the other site's images are not used (decided Dec 6). We also dropped 296 images with no recorded skin type and 33 with no source website. That leaves **8,740 images**.
5. **Splits** keep F17k-C's own train / validation / test assignments, which were designed so near-duplicate images never land on both sides:

| Split | Images | FST I–II / III–IV / V–VI | Dark-skin (V–VI) tumors: malignant / benign |
|---|---|---|---|
| Train | 6,119 | 3,816 / 1,781 / 522 | 53 / 71 |
| Validation | 885 | 557 / 249 / 79 | 8 / 8 |
| Internal test | 1,736 | 1,092 / 509 / 135 | 12 / 23 |
| **DDI (external test)** | 656 | 208 / 241 / 207 | **48 / 159** |

6. **DDI** (arrived Dec 6) is the external test: 656 biopsy-confirmed photos from Stanford, balanced across skin types, 171 malignant. It is never used for training, tuning or checkpoint choice. The images and per-image outputs stay in gitignored folders (`data/ddi/`, `results/preds_ddi/`) under its no-redistribution agreement.
7. **Code:** `src/data/f17k.py` (labels, skin-type groups, splits), `src/data/datasets.py` (image loading and standard augmentation), `src/data/ddi.py` (DDI loader), `scripts/make_splits.py` and `scripts/prepare_images.py` (rebuild everything from scratch). Image loading runs at 754 images/s, faster than the GPU trains.

### Re-check (Dec 6)
- **Splits intact:** no image in two splits, every file present and readable; DDI matches the published counts and the loader reads it correctly.
- **Labels agree across datasets:** malignant vs. benign means the same in both (e.g. mycosis fungoides is malignant in both).
- **No overlap between DDI and F17k-C:** no identical files; all 21 image-fingerprint near-matches were checked by eye and are different photos.
- **A few leftover duplicates inside F17k-C:** 2 internal-test images (a squamous cell carcinoma and a Lyme disease photo) are recolored or cropped copies of training images; looser matching suggests up to about 7 tumor images, none on dark skin. Kept as is and reported as a limitation (decided Dec 6).
- **DDI's dark-skin cancers are a different disease mix:** of the 48 malignant FST V–VI images, 26 are mycosis fungoides (a skin lymphoma that looks like a rash) and none is basal cell carcinoma; light-skin cancers are mostly basal and squamous cell carcinoma.

### Why
- **Three-way training, scored by P(malignant).** DDI contains only tumors (benign vs. malignant), so the main metric is "malignant vs. benign among tumors". Training on all three classes keeps all images, rather than only the tumors, while still producing a malignancy score that transfers to DDI.
- **DDI as the external test** because it is biopsy-confirmed (the diagnosis is certain), comes from a different source than the training photos (a hospital, not dermatology websites), and has roughly equal numbers of each skin-type group, which is exactly what a fairness comparison needs.
- **Unknown skin types were dropped** because both the fairness metric and Group DRO need a skin type for every image.

### For the presentation
- **Dataset slide facts:** 8,740 Fitzpatrick17k-C clinical photos (114 conditions) for training and internal testing; DDI's 656 biopsy-confirmed photos as the external test.
- **The imbalance is the motivation in numbers:** only **8.5%** of training images are FST V–VI, and only **124** dark-skin tumor images exist for training, compared with 1,074 for FST I–II.
- **Likely question, "Why only part of F17k-C?":** we used the images from one of its two source websites; the other site's images are not used in this project.
- **Likely question, "Are the skin-type labels reliable?":** in F17k-C they were assigned from the photos by annotators, so they contain some noise. Grouping into three bands (I–II, III–IV, V–VI) reduces the effect of off-by-one disagreements.

---

## B3: Training harness and baselines (Dec 2)

### What happened
1. **Training code** (`src/train.py`): one script driven by a small config file per experiment (`configs/`).
   - Pretrained backbone, all layers fine-tuned, new 3-class output layer
   - 20 epochs, batch 32, 224 px images, mixed precision
   - AdamW optimizer, weight decay 0.05; learning rate for the pretrained layers 1e-4 (ResNet-50), 2e-5 (ViT-S), 1e-5 (ViT-B), and 1e-3 for the new output layer; 1 warm-up epoch then cosine decay; gradient clipping at 1.0
   - Augmentation: random crops (60–100% of the image), horizontal and vertical flips, rotation up to 20°
   - The checkpoint kept is the epoch with the best **overall validation ROC-AUC, malignant vs. benign**. Test sets are never used for any choice.
2. **Evaluation code** (`src/evaluate.py`): per-skin-type ROC-AUC, the gap, 3-class balanced accuracy, and 95% **bootstrap confidence intervals** (1,000 resamples within each skin-type × label cell). With 3 seeds, all seeds are scored on the same resamples, so the interval reflects test-set noise, while the seed spread reflects training noise. Verified against scikit-learn (exact match) and on fake data with a planted gap (recovered correctly).
3. **Nine runs:** 3 backbones × 3 random seeds, 2 hours in total. Some ViT-B epochs ran 3× slower while a game shared the GPU; this changed speed only, not results.
4. **Figure 1** (`results/figures/fig1_baseline_gap.png`): one basal cell carcinoma photo per skin-type group above per-group ROC-AUC bars with confidence intervals, for DDI and the internal test.

### Results (malignant vs. benign ROC-AUC, mean of 3 seeds, 95% CI)

| Backbone | Validation | Internal test | DDI | Gap on internal test (I–II − V–VI) | Gap on DDI |
|---|---|---|---|---|---|
| ResNet-50 (ImageNet) | 0.821 | 0.808 [0.77, 0.84] | 0.641 [0.60, 0.69] | +0.05 [−0.12, +0.22] | +0.05 [−0.07, +0.17] |
| **DINOv2 ViT-S/14** | 0.876 | **0.864** [0.84, 0.89] | 0.636 [0.59, 0.68] | −0.02 [−0.13, +0.12] | +0.05 [−0.06, +0.17] |
| DINOv2 ViT-B/14 | 0.890 | 0.879 [0.85, 0.90] | 0.608 [0.57, 0.65] | −0.01 [−0.12, +0.15] | **+0.15 [+0.04, +0.27]** |

A positive gap means worse on darker skin. The full table is in `results/metrics_summary.csv`; per-seed values are in `results/metrics_per_seed.csv`.

### What the results mean
1. **DINOv2 helps on F17k-C but not on DDI.** It beats ResNet-50 by 6–7 AUC points on the internal test, but on DDI all three backbones score about 0.61–0.64. DDI is much harder for every model, as Daneshjou et al. found for published models.
2. **Bigger isn't better here.** ViT-B is within noise of ViT-S internally, 2.6× slower, varies more between seeds, overfits quickly (best epochs 3, 6 and 11), and is the worst on DDI's dark skin (AUC 0.48, chance level). **ViT-S/14 was chosen for B4** before DDI arrived: ViT-B's higher validation AUC (0.890 vs. 0.876) was within noise, and ViT-S was steadier and faster.
3. **The gap depends on the test set.** On the internal test no backbone shows a gap. On DDI every backbone points the expected way (worse on dark skin); only ViT-B's gap is significant. Possible reasons:
   - **Case mix:** DDI's dark-skin cancers are mostly mycosis fungoides, which looks like a rash, while light-skin cancers are mostly carcinomas. Adjusted for disease mix (B4), the DDI gap shrinks to about zero.
   - **Cleaned data and source shift:** on cleaned dermatology-website photos like the training data, dark skin isn't disadvantaged; on hospital photos it is.
   - **Small samples:** with 48 dark-skin cancers in DDI and 12 in the internal test, the intervals are about ±0.1 wide. **"No significant gap" is not proof of "no gap".**

### Re-check (Dec 6)
- **Configs and run records match the documentation:** learning rates, 20 epochs, batch 32, weight decay 0.05; ViT-B best epochs 3, 6, 11; mean validation AUCs 0.821 / 0.876 / 0.890.
- **No test data used for any choice:** checkpoints are picked on validation AUC only; test predictions are written once, after training; DDI is scored separately afterwards.
- **Metrics independently verified:** every baseline AUC and gap on the internal test and DDI was recomputed with scikit-learn and matches `src/evaluate.py` to within 0.00005 (rounding in the saved predictions).
- **Wording fix:** the talk script implied ViT-S won on validation; ViT-B was higher but within noise, so the reason for choosing ViT-S is stability and speed.

### Why
- **Three seeds:** the gap differences between methods are small, so we need to know how much a result changes just from rerunning with a different random start. Seed spread for the gap was 0.01–0.07, smaller than the bootstrap interval, so test-set size is the main source of uncertainty.
- **Selecting on overall validation AUC, not per-group:** validation has only 16 dark-skin tumors, so choosing checkpoints by per-group scores would be tuning on noise.
- **Plain cross-entropy for baselines:** any rebalancing would itself be a mitigation; keeping baselines plain makes the B4 comparison fair.

### For the presentation
- **Figure 1 is your Background figure.** Walk through it: "Same cancer, three skin types. Below: how well each model separates malignant from benign tumors in each group, on the biopsy-confirmed DDI set and on our own held-out test."
- **The headline:** "On photos like the training data, there's no gap. On a biopsy-confirmed hospital set, every model is worse on dark skin, and much worse overall."
- **Likely questions:**
  - *"Why not just report accuracy?"* Accuracy depends on the decision threshold and on how many cancers are in the set. ROC-AUC measures how well the model ranks malignant above benign, whatever the threshold, so it compares fairly across groups with different cancer rates.
  - *"Why is DDI so much harder?"* Every DDI lesion was biopsied because it looked suspicious, so benign and malignant look alike; the training photos are textbook examples from dermatology websites.
  - *"Why DINOv2 if it's no better on DDI?"* It was chosen on validation data before DDI existed, which is the honest order; on DDI the choice of backbone makes little difference.

---

## B4: Mitigations and case-mix analysis (Dec 2; judged on DDI Dec 6)

### What happened
1. **Three fixes implemented** on DINOv2 ViT-S/14, everything else identical to the E1 baseline:
   - **E2, skin-tone color shift** (`src/data/skin_tone_aug.py`): each training image is converted to CIELAB color space, its skin tone is measured as the Individual Typology Angle (ITA) from the median lightness and yellowness, and the whole image is shifted so its tone lands on a randomly drawn ITA between −50 (dark) and +60 (very light). Applied to half of the training images. A uniform shift keeps the lesion's contrast with the skin around it.
   - **E3, balanced sampling:** each of 9 groups (3 skin-type groups × 3 labels) is drawn equally often. The 53 dark-skin malignant training images are therefore seen about 14 times per epoch instead of once.
   - **E4, Group DRO** (Sagawa et al. 2020): the model keeps a weight for each of the same 9 groups and raises the weight of whichever group currently has the highest loss (step size 0.01).
2. **Checks before training:**
   - The color conversion round-trips exactly.
   - **ITA measured on our photos tracks the Fitzpatrick labels**: median ITA 50 for FST 1, 33 for FST 2, 19, 7, −8, and −30 for FST 6 (150 training images per type; re-measured Dec 6 on training images only). This validates using ITA to simulate skin types.
   - In a toy test, Group DRO raised the weight of an artificially hard group from 0.11 to 0.69.
   - The balanced sampler draws every cell 632–722 times per epoch.
3. **Case-mix analysis** (`src/evaluate.py`, evaluation only): restrict to tumor diagnoses that appear in both FST I–II and V–VI, then reweight the light-skin images so their disease mix matches the dark-skin group's (direct standardization). On DDI this keeps 28 diagnoses, covering 189 of 208 light-skin and 170 of 207 dark-skin tumors.
4. **Training:** 9 runs (3 fixes × 3 seeds), about 8 minutes each, all finished without errors. Best checkpoints came from epochs 5–20 (validation AUC 0.853–0.908).
5. **Report:** `scripts/b4_report.py` writes the winner tables (`results/b4_winner_table.md` for DDI, `results/b4_winner_table_test_internal.md` for the internal test) and Figure 3 (`results/figures/fig3_gap_by_method.{png,pdf}`, plus an `_test_internal` version).

### Re-check (Dec 6)
- **Configs and run records:** each fix config differs from E1 only by its `mitigation` entry; all 9 runs used the stated settings (color-shift probability 0.5, Group DRO step 0.01).
- **Code reviewed:** Group DRO follows Sagawa et al.'s online algorithm (weights rise for high-loss groups, then renormalize); final weights favor dark-skin benign tumors (~0.21), as expected. Balanced sampling draws each of the 9 groups equally often with the epoch length unchanged.
- **Numbers verified independently:** every paired difference (overall AUC, dark-skin AUC, |gap|) on DDI and the internal test was recomputed with scikit-learn and matches the evaluation script to within 0.0001.
- **ITA check re-measured on training images only** (it had included the other source site's images): medians 50, 33, 19, 7, −8, −30 for FST 1–6, still monotonic. Poster, report and this file updated.
- **Borderline call to know about:** color shift's overall AUC drop is 2.06 points, just over the 2-point limit. Its eligibility doesn't change the outcome: its gap widened, so it couldn't win either way.

### Results on DDI, the test the winner rule uses (malignant vs. benign ROC-AUC, mean of 3 seeds, 95% CI)

| Method | Overall AUC | FST V–VI AUC | Gap (I–II − V–VI) | Δ overall AUC vs. E1 | Δ \|gap\| vs. E1 | Eligible |
|---|---|---|---|---|---|---|
| Baseline (E1) | 0.636 | 0.569 | +0.054 [−0.06, +0.17] | — | — | — |
| Color shift (E2) | 0.616 | 0.503 | +0.135 [+0.01, +0.26] | −0.021 [−0.043, −0.000] | +0.081 [−0.028, +0.137] | no |
| Balanced sampling (E3) | 0.646 | 0.585 | +0.054 [−0.06, +0.17] | +0.009 [−0.017, +0.033] | −0.000 [−0.061, +0.054] | yes |
| Group DRO (E4) | 0.604 | 0.523 | +0.077 [−0.04, +0.20] | −0.033 [−0.060, −0.005] | +0.023 [−0.048, +0.085] | no |

Case-mix-adjusted gaps on DDI: E1 −0.045 [−0.21, +0.13], E2 +0.013, E3 +0.054, E4 +0.048 (all CIs include zero). The adjusted estimate is **fragile**: after reweighting, the 189 light-skin tumors carry the information of about 62 images.

**Internal test:** gaps −0.025 (E1), −0.010 (E2), −0.021 (E3), −0.042 (E4); none significantly different from E1. Balanced sampling is the only fix that significantly improves overall AUC here (+0.015 [+0.001, +0.029]).

### What the results mean
1. **No fix narrows the DDI gap.** Color shift makes it significantly worse for dark skin: dark-skin AUC drops by 0.066 [−0.111, −0.022]. Group DRO lowers accuracy for everyone. Both lose more than 2 points overall, so neither is eligible.
2. **Balanced sampling ties the baseline exactly** (gap 0.0536 vs. 0.0540) and keeps accuracy. Decided Dec 6: a |gap| difference below 0.001 (the reported precision) is a tie, so **there is no winner**.
3. **Disease mix explains much of the raw gap.** After equalizing the disease mix, no method shows a dark-skin deficit.
4. **E5 (combining fixes) was cut** (decided Dec 2): no single fix helped, so there was nothing to combine.

### Why
- **Same groups for E3 and E4** (skin type × label) so the two fixes differ only in *how* they up-weight rare groups (resampling images vs. reweighting the loss), not *which* groups.
- **Direct standardization toward the dark-skin mix** because reweighting the dark-skin group would make the estimate even noisier.
- **Paired comparisons:** every method is scored on the same 1,000 bootstrap resamples, so differences from the baseline cancel out the shared test-set noise. That's why the Δ columns have much narrower CIs than the raw gaps.

### For the presentation
- **Headline:** "On a biopsy-confirmed test set, none of three standard fixes closed the skin-tone gap, and the most popular one, recoloring photos, made dark-skin performance significantly worse."
- **Figure 3** is your main Results figure: gap on the left, overall accuracy on the right, baseline in grey, ineligible region shaded.
- The ITA-vs-Fitzpatrick check is a simple validation to show: the color measure the augmentation uses really does track dermatologist skin-type labels.
- **Practical takeaway for clinicians:** test a fairness fix on biopsy-confirmed data from your own setting before trusting it; recoloring isn't a safe default.
- **Likely questions:**
  - *"So which method should I use?"* None closed the gap. Balanced sampling is the only one that did no harm and slightly improved overall accuracy.
  - *"Why did recoloring hurt?"* A color shift can't change texture or how a lesion's appearance changes on darker skin, so the model may learn color cues that don't hold on real dark-skin photos. Generative approaches (Ktena et al. 2024) try to address this.
  - *"Is the study big enough?"* DDI has 48 dark-skin cancers; it can rule out large changes in the gap but not small ones. That's a limitation to state openly.

---

## B5: Grad-CAM explanations (Dec 2; redone Dec 6)

### Re-check (Dec 6)
- **Selection rule reproduces the figure:** re-running the rule on the saved internal-test predictions picks exactly the 8 images shown; the explained model reproduces the saved P(malignant) (drift 0.0000).
- **Wording fix:** headers and captions said "least confident misses", but the rule picks the misses with the *lowest* P(malignant), i.e. the most confidently wrong. Now "Missed (lowest P)" in the figure and "the two misses with the lowest P(malignant)" in the poster and report captions.
- **Center-share numbers** (`results/gradcam_center_summary.md`) are on DDI only and match the report and talk script.
- **Noticed:** at the model's own top choice, the baseline labels only 41 of DDI's 171 malignancies "malignant" (70 non-neoplastic, 60 benign). ROC-AUC doesn't show this because it ignores thresholds. Added Dec 6 (user decision) to the report's Discussion and the talk script's likely questions; not on the poster.

### What happened
1. **Grad-CAM for the vision transformer** (`scripts/fig_gradcam.py`, no new dependency). For each image, it computes which 14×14-pixel patches pushed the model toward "malignant", using gradients of the malignant score.
   - **First attempt gave blank maps.** DINOv2 classifies from a single summary token (CLS), so the last block's patch outputs never affect the prediction and get zero gradient. The standard fix for ViTs is to read the patches *entering* the last block's attention, which does feed the summary token. After that the maps worked.
   - The recomputed P(malignant) matches the saved predictions exactly, so the figure shows the same model the results came from.
2. **Figure 4** (`results/figures/fig4_gradcam.{png,pdf}`): baseline E1, seed 0, on internal-test malignant tumors (Fitzpatrick17k images, CC BY-NC-SA; DDI images can't be redistributed). For light (FST I–II) and dark (FST V–VI) skin: the 2 most confident correct calls and the 2 most confident misses. Picked by script; the cases are listed in `results/fig4_gradcam_cases.csv`.
3. **Quantitative check on DDI** (`scripts/gradcam_center.py`, numbers only): for all 97 DDI malignant tumors on light or dark skin, the share of each heatmap that falls in the central square covering half the image. A heatmap spread evenly scores 0.5; clinical photos usually frame the lesion in the center, so a higher share roughly means "looking at the lesion". Results are in `results/gradcam_center_summary.md`:

| Subset | FST I–II | FST V–VI | Difference |
|---|---|---|---|
| All malignant | 0.66 (n=49) | 0.71 (n=48) | −0.05 [−0.14, +0.04] |
| Correct calls | 0.82 (n=9) | 0.87 (n=12) | −0.05 [−0.19, +0.09] |
| Misses | 0.63 (n=40) | 0.66 (n=36) | −0.04 [−0.14, +0.07] |

### What the figure shows
- **Correct calls** (melanomas, a basal cell carcinoma) have maps on the lesion, on both skin types.
- **Misses** have scattered maps with no clear focus: actinic keratoses on light skin, mycosis fungoides and Kaposi sarcoma on dark skin. The dark-skin misses are flat, rash-like cancers, the same diseases that dominate DDI's dark-skin cancers.
- **The DDI check agrees:** correct calls put much more of their evidence on the center than misses (about 0.82–0.87 vs. 0.63–0.66), and **there is no difference by skin type**. When the model looks at the lesion it tends to be right, on any skin.
- **Limits:** "center" stands in for "lesion" because there are no lesion outlines; with 9–12 correct calls per group the CIs are wide.

### Why
- **Grad-CAM** because it's class-specific (it answers "why malignant?"), it's the method cited in the plan, and it needs no extra library.
- **Fixed selection rule** so nobody can say the examples were cherry-picked to tell a story.
- **Most confident cases** because they show the model's clearest behavior; borderline cases tend to give noisy maps.

### For the presentation
- **Where it goes:** Figure 4 is the Discussion figure. Use it to show the model focuses on lesions when it's right and scatters when it's wrong.
- **Point at the dark-skin misses:** mycosis fungoides and Kaposi sarcoma look like rashes or bruises, not tumors; that's the disease-mix story behind the DDI gap.
- **Likely questions:**
  - *"Are these representative?"* No, and the caption says so: they are the most confident cases, picked by a fixed rule, and 8 images can't show a trend. The DDI center-share numbers are the measured version.
  - *"Why is P(malignant) 1.00 or 0.00?"* The selection rule picks the most extreme cases by design. No threshold was tuned on test data.
  - *"Does the model look at different things on dark skin?"* Not measurably: on DDI, the share of evidence on the lesion area is the same for light and dark skin.

---

## B6: Poster (Dec 2–3, closed)

### Re-check (Dec 6)
- **Numbers:** every value on the poster matches the results files (values on rounding boundaries checked at full precision).
- **Rubric gaps fixed (user approved):**
  - Results now opens with a **"New here"** bullet (the rubric's "novelty of results emphasized"), without claiming "first".
  - Conclusion has a **"What drove the results"** bullet (the rubric's "how the experimentation and model influenced the results").
- **To make room:** Figure 4 at 60% of the column, Figure 2 at 88%, tighter spacing in the middle column, shorter first Conclusion bullet. All columns end inside the page.

### What happened (so far)
1. **Figure 2, the pipeline diagram** (`scripts/fig_pipeline.py`): data → F17k-C splits and DDI → DINOv2 + one fix → per-skin-type evaluation. F17k-C counts are read from the split files, so the figure can't drift from the data.
2. **Poster source** (`poster/poster.tex`, tikzposter, landscape 48×36 in): three columns.
   - Left: Abstract, Background & motivation, Figure 1.
   - Middle: Experimentation & model, Figure 2, a table of *all* experiments including the cut and unsuccessful ones.
   - Right: Results (Figures 3 and 4), Conclusion, References.
   - References are numbered in order of appearance, 10 in total.
3. **Talk script** (`poster/talk-script.md`): about 600 words, timed sections that each point to a part of the poster, and short answers to likely questions.
4. **PDF built** (`poster/poster.pdf`, preview `poster/poster-preview.png`) with Tectonic, a single-file LaTeX engine installed without sudo. Two layout fixes were needed: tikzposter kept its A0 page width internally (columns filled only 65% of the page), and the right column overflowed, so Conclusion and References moved to the middle column.
5. **Poster-sized figures (Dec 3).** At 48 in, text inside the figures printed at only 8–9 pt against 25 pt body text. Each figure script now takes `--poster` and writes a `*_poster` version with larger type, shorter labels and no in-figure title or footnote (that information moved into the captions). The poster uses these; the report versions are unchanged. In-figure text now prints at roughly 14–22 pt (smallest in Figures 2 and 4). Regenerate with `python scripts/fig_baseline_gap.py --poster`, `scripts/fig_pipeline.py --poster`, `scripts/b4_report.py --poster`, `scripts/fig_gradcam.py --poster`.

### Why
- **Layout follows the rubric's point weights:** Background and Experimentation (30 points each) get the most space, and every graded section has a figure.
- **The experiments table lists failures openly** because the rubric explicitly asks for unsuccessful experiments.
- **The abstract avoids jargon** because it's graded on whether someone outside deep learning could follow it.

---

## B7: Final report (Dec 3– , draft)

### What happened
1. **Format:** IEEE conference format (IEEEtran LaTeX), built with Tectonic. Source in `report/report.tex` and `report/refs.bib`; build with `cd report && ~/.local/bin/tectonic report.tex`. The draft is 6 pages of body text plus references on page 7, which meets the 4–6 page rule (references excluded).
2. **Structure, mapped to the rubric:**
   - Abstract (5 pts): plain language, written for readers outside deep learning.
   - I. Introduction and Background (20 pts): problem, Fitzpatrick scale, the gap metric, prior work and what it leaves open, the dataset, **Fig. 1**.
   - II. Methods and Experiments (30 pts): pipeline (**Fig. 2**), data cleaning and splits (Table I), model and training settings, the three fixes, evaluation and the pre-registered decision rule, the disease-mix analysis, Grad-CAM, and a subsection on **every experiment including the unsuccessful ones** and the problems hit along the way.
   - III. Results (20 pts): all runs (Table II), paired comparisons and adjusted gaps (Table III), **Fig. 3** (main result), **Fig. 4** (Grad-CAM) with the center-share check.
   - IV. Discussion and Conclusion (10 pts): versus expectations, how the methods shaped the results, implications, limitations, future work.
   - Code Availability (required for the 50 Experimentation + Results points), Group Member Roles (5 pts, solo author with the AI-assistance disclosure), References (18 entries).
3. **Figures for a two-column page:** the tall poster layouts of Figs. 1 and 4 took most of a page each, so both scripts gained a `--report` option with short, wide layouts. Figs. 2 and 3 reuse the poster versions.
4. **Depth beyond the poster** came from existing results only (no new training): hyperparameters, seed standard deviations, internal-test numbers, paired differences, adjusted gaps, the ITA check, the Group DRO unit test, the center-share numbers, and the bugs that were found and fixed.

### What to know for the final review
- **Code Availability needs the public link.** The report already contains `https://github.com/adharshvanchi/elec576-skin-tone-fairness`, but the repo stays private until you ask, and a private link earns no Experimentation or Results points.
- **DDI** arrived Dec 6 and is now the external test; the report text must be updated to DDI results.
- **Poster feedback (Dec 9)** should be folded in before submission.
- **AI disclosure:** check that the wording in Group Member Roles matches the course's AI policy.

### Re-check and per-diagnosis breakdown (Dec 6)
- **Rubric check:** IEEE format (Times-style font), 4 figures (Background, Experimentation and Results each have one), every citation resolves and every reference is cited, Discussion covers all four rubric points, roles section present.
- **Page rule (user decision):** 6 pages of non-reference content; references may run onto page 7. To fit the new material, Figure 3 is at 64% and Figure 4 at 86% of the page width, Figure 4 is defined earlier in the source (so it lands on page 6), and a few repeated Discussion sentences were cut.
- **Novelty sentence:** Results now opens by stating what is new, mirroring the poster.
- **Per-diagnosis breakdown** (`python scripts/ddi_by_diagnosis.py` → `results/ddi_by_diagnosis.md`, Table IV in the report). A DDI diagnosis is all malignant or all benign, so each cancer family is scored against all benign tumors of the same skin group:
  - **Mycosis fungoides on dark skin: AUC 0.44 [0.35, 0.53]**, below chance (26 cases; only 3 on light skin, too few to score).
  - **Squamous cell carcinoma: 0.76 on both skin types**: same cancer, same performance.
  - **Without mycosis fungoides the baseline gap reverses**: −0.084 [−0.226, +0.053]; dark-skin AUC rises from 0.57 to 0.72. Same for every fix.
  - **Color shift:** gap without mycosis fungoides is −0.052, so most of its harm on dark skin fell on this one cancer.
- **What to say:** "The model isn't bad at dark skin in general; it misses one rash-like cancer that is common on dark skin in DDI and almost absent from what it learned from."
- **Likely question:** *"Isn't that just a different disease, not a skin-tone problem?"* Partly, and that's the point: who gets which disease differs by skin type, so a training set that lacks those diseases produces a gap on darker skin even if the model handles skin color fine.


### B7 update (Dec 9): disease distribution table
- **What:** Report Table V counts malignant images by cancer family and skin group, in the training split and in DDI (`python scripts/disease_distribution.py`).
- **Key numbers:** mycosis fungoides is 54% (26/48) of DDI's dark-skin cancers but only 5 of the 53 dark-skin malignant training images. Basal cell carcinoma: 139 light-skin training images, 3 dark-skin. Training also labels actinic keratosis malignant (68 images); DDI does not.
- **What to say:** "The model saw 5 dark-skin examples of the cancer that makes up half of its dark-skin test. No reweighting or recoloring can create those examples."
- **Likely question:** "Isn't 5 of 53 (9%) similar to the light-skin share (6%)?" Yes, in proportion. The problem is the shift: mycosis fungoides is a minor share of training cancers on any skin type, but the majority of DDI's dark-skin cancers. The model is tested on a disease mix it barely trained on.

### B7 update (Dec 9): concurrent paper cited
- **Paper:** "When Fairness Transfer Backfires: Dark-Skin Inversion in Dermatology Foundation Models and a Minimal In-Distribution Fix", anonymous, MICCAI 2026 FAIMI workshop (OpenReview yYhsCQx7Ro). Five frozen foundation models (incl. DINOv2) with linear probes trained on original Fitzpatrick17k, tested on DDI.
- **Agrees with us:** DDI dark-skin cancers are 54% mycosis fungoides; Group DRO and tone-balanced reweighting don't rescue dark skin; disease mix, not skin tone, drives the failure.
- **Differs:** their dark-skin AUC is below chance (0.37–0.45) with frozen probes; ours is 0.57 with fine-tuning on cleaned F17k-C. Their fix (PTFC) fits per-tone readouts on ~20 DDI labels per class; we never train on DDI.
- **What's still ours:** pre-specified rule, 3 seeds, fine-tuned models, skin-tone recoloring (which they don't test), paired comparisons.
- **How we use it:** corroboration only. Reviewers criticized its rigor, and its samples are as small as ours (48 dark-skin cancers; 12–16 in its control).

## Glossary (for non-specialist listeners)

| Term | Plain meaning |
|---|---|
| **Fitzpatrick skin type (FST)** | Six-point dermatology scale of skin tone and sun response: I (very fair, always burns) to VI (deeply pigmented, never burns) |
| **ROC-AUC** | Chance that the model gives a randomly chosen malignant lesion a higher cancer score than a randomly chosen benign one; 0.5 is guessing, 1.0 is perfect |
| **Gap** | ROC-AUC on FST I–II minus ROC-AUC on FST V–VI; positive means the model is worse on darker skin |
| **Bootstrap 95% CI** | Range the result would plausibly fall in if the test set were redrawn; made by resampling the test images 1,000 times |
| **Seed** | Starting point for the random parts of training; rerunning with three seeds shows how much results vary by chance |
| **Backbone** | The pretrained image-understanding part of the model, before the final classification layer |
| **Fine-tuning** | Continuing to train a pretrained model on our images so it adapts to skin lesions |
| **DINOv2** | A vision model from Meta trained without labels on 142 million images |
| **Group DRO** | Training that up-weights whichever group the model currently does worst on |
| **Balanced sampling** | Showing the model each group equally often during training, regardless of how many images it has |
| **Color augmentation (ITA)** | Recoloring training photos to simulate other skin tones; the Individual Typology Angle is a standard number for skin tone computed from color |
| **External test** | Images from a source the model never saw during training, to check that it generalizes |
| **Case mix** | Which diseases each group's images contain; differences can make one group look easier or harder independent of skin tone |
