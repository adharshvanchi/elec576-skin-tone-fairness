# Development documentation: what was done, why, and what to say about it

**Project:** Closing the skin-tone gap in AI skin-lesion triage (ELEC 576, Ramadharsh Vanchinathan)
**Covers:** buckets B0–B3 (Nov 24 – Dec 2, 2026). Updated at each bucket checkpoint.

This document is the narrative companion to `dev-plan.md`, which holds the charter, the decision log and the schedule. Each bucket section answers three questions: **what happened**, **why it was done that way**, and **what you need to know for the poster and presentation**. A glossary of terms for non-specialist listeners is at the end.

---

## The project in four sentences (abstract material)

AI models that flag skin cancer from photos have been reported to work worse on darker skin, because they are trained mostly on images of light skin. This project asks which **low-cost fix** best closes that gap: recoloring training images to simulate other skin tones, sampling training images so every skin-tone group is equally represented, or a training objective (Group DRO) that focuses on the worst-served group. Models are trained on a cleaned public dataset of 11,000 clinical photos (Fitzpatrick17k-C) and tested on images from a **different website** that the models never saw, stratified by Fitzpatrick skin type. The first finding: with modern pretrained models and cleaned data, **the baseline gap was not statistically detectable**, which changes the question from "which fix shrinks the gap" to "do these fixes help or hurt when the gap is small, and is the gap hidden by differences in which diseases each group has".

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
| External test | DDI (Stanford) when access arrives; until then a held-out set (became the Atlas Dermatologico hold-out in B2) |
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

## B2: Data pipeline (Dec 1–2)

### What happened
1. **Metadata:** downloaded the official F17k-C table (11,394 images) and verified it byte-for-byte against the Zenodo release (matching checksum).
2. **Images:** 79% of the original image links (the DermaAmin website) are dead; all 25 sampled returned "404 not found". The F17k-C authors publish all 16,577 images as one archive, which you downloaded in a browser because Zenodo was blocking this machine. Every one of the 11,065 images used was found and opens correctly (`results/image_check.json`).
3. **Labels:** F17k-C labels every image as **non-neoplastic** (rashes, inflammation; 72%), **benign** tumor (13%) or **malignant** tumor (15%).
4. **Dropped:** 296 images with no recorded skin type and 33 with no source website (2.9% in total).
5. **Splits:** images come from two dermatology atlas websites, so we used the website as the split:

| Split | Source website | Images | FST I–II / III–IV / V–VI | Dark-skin (V–VI) tumors: malignant / benign |
|---|---|---|---|---|
| Train | DermaAmin | 6,119 | 3,816 / 1,781 / 522 | 53 / 71 |
| Validation | DermaAmin | 885 | 557 / 249 / 79 | 8 / 8 |
| Internal test | DermaAmin | 1,736 | 1,092 / 509 / 135 | 12 / 23 |
| **External test** | **Atlas Dermatologico** | 2,325 | 522 / 1,293 / 510 | **56 / 23** |

Train, validation and internal test keep F17k-C's own split assignments, which were designed so near-duplicate images never land on both sides.

6. **Code:** `src/data/f17k.py` (labels, skin-type groups, splits), `src/data/datasets.py` (image loading and standard augmentation), `src/data/ddi.py` (DDI loader, ready for when access arrives), `scripts/make_splits.py` and `scripts/prepare_images.py` (rebuild everything from scratch). Image loading runs at 754 images/s, faster than the GPU trains, so it is not a bottleneck.

### Why
- **Three-way training, scored by P(malignant).** DDI contains only biopsied tumors (benign vs. malignant), so the main metric is "malignant vs. benign among tumors". Training on all three classes keeps all 11,000 images, rather than only the 3,190 tumors, while still producing a malignancy score that transfers to DDI.
- **Website hold-out as the external test.** A different website means different cameras, lighting, photographers and patient populations, which is a real distribution shift, like deploying a model at a new hospital. It also happens to contain **more dark-skin tumors (79)** than the official test split (48), so the skin-tone comparison is less noisy.
- **Unknown skin types were dropped** because both the fairness metric and Group DRO need a skin type for every image.

### For the presentation
- **Dataset slide facts:** 11,065 clinical photos, 114 conditions, Fitzpatrick skin types I–VI, from two public dermatology atlases; trained on one, tested on the other.
- **The imbalance is the motivation in numbers:** only **8.5%** of training images are FST V–VI, and only **124** dark-skin tumor images exist for training, compared with 1,074 for FST I–II.
- **Say "external" carefully:** the Atlas set is a *different-website* hold-out, not a different-hospital or biopsy-confirmed set. DDI is the true external test and will replace it if access arrives.
- **Likely question, "Are the skin-type labels reliable?":** they were assigned from the photos by annotators, not measured in person, so they contain some noise. Grouping into three bands (I–II, III–IV, V–VI) reduces the effect of off-by-one disagreements.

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
4. **Figure 1** (`results/figures/fig1_baseline_gap.png`): one basal cell carcinoma photo per skin-type group above per-group ROC-AUC bars with confidence intervals, for both test sets.

### Results (malignant vs. benign ROC-AUC, mean of 3 seeds, 95% CI)

| Backbone | Validation | External test (Atlas) | Internal test | Gap on Atlas (I–II − V–VI) | Gap on internal test |
|---|---|---|---|---|---|
| ResNet-50 (ImageNet) | 0.821 | 0.766 [0.73, 0.80] | 0.808 | −0.02 [−0.13, +0.11] | +0.05 [−0.12, +0.22] |
| **DINOv2 ViT-S/14** | 0.876 | **0.842** [0.81, 0.87] | 0.864 | −0.04 [−0.12, +0.06] | −0.02 [−0.13, +0.12] |
| DINOv2 ViT-B/14 | 0.890 | 0.836 [0.81, 0.86] | 0.879 | −0.06 [−0.14, +0.02] | −0.01 [−0.12, +0.15] |

A positive gap means worse on darker skin. The full table is in `results/metrics_summary.csv`; per-seed values are in `results/metrics_per_seed.csv`.

### What the results mean
1. **Modern self-supervised backbones help a lot.** DINOv2 beats the ImageNet ResNet-50 by 6–8 AUC points on both test sets, at the same training cost for ViT-S.
2. **Bigger isn't better here.** ViT-B is within noise of ViT-S, 2.6× slower, varies more between seeds, and overfits quickly (training loss near zero; best epochs 3, 6 and 11). **ViT-S/14 was chosen for B4.**
3. **No baseline shows a significant skin-tone gap.** Every gap's confidence interval includes zero, and on the Atlas test the dark-skin AUC is, if anything, slightly *higher*. Possible reasons:
   - **Cleaned data:** removing duplicates and mislabeled images may remove shortcuts that hurt minority groups.
   - **Stronger backbones:** DINOv2's self-supervised pretraining on 142 million diverse images may generalize across skin tones better than older models.
   - **Case mix:** different skin-type groups have different diseases. Among Atlas dark-skin tumors, 19% are melanoma, compared with 4% for light skin, and the benign conditions differ too. Some diagnoses are easier to tell apart than others, so the raw gap mixes skin-tone effects with disease-mix effects. B4's case-mix analysis tests this directly.
   - **Small samples:** with 79 dark-skin tumors, the confidence intervals are about ±0.1 wide. A real gap of a few points could exist and still be undetectable. **"No significant gap" is not proof of "no gap".**
4. **ResNet-50 is the closest to the published pattern:** its internal-test gap for malignant vs. all other images is +0.10 [−0.03, +0.23], positive but not significant. This hints that older models show more of the gap.

### Why
- **Three seeds:** the gap differences between methods are small, so we need to know how much a result changes just from rerunning with a different random start. Seed spread for the gap was 0.01–0.04, smaller than the bootstrap interval, so test-set size, not training randomness, is the main source of uncertainty.
- **Selecting on overall validation AUC, not per-group:** validation has only 16 dark-skin tumors, so choosing checkpoints by per-group scores would be tuning on noise.
- **Plain cross-entropy for baselines:** any rebalancing would itself be a mitigation; keeping baselines plain makes the B4 comparison fair.
- **Framing decision (Dec 2):** rather than search for a setting where the gap appears, which would be cherry-picking, we report the null honestly and add an analysis that explains it.

### For the presentation
- **Figure 1 is your Background figure.** Walk through it: "Same cancer, three skin types. Below: how well each model separates malignant from benign tumors in each group. The bars are roughly level; the whiskers show the uncertainty."
- **Lead with the honest finding:** "Prior work reported large gaps. On cleaned data with a modern backbone, we could not detect one, so we asked whether the cheap fixes still matter, and whether the disease mix hides a gap." Graders reward novelty of results, and a careful null with an explanation is novel.
- **Experimentation section:** the three-backbone comparison is your first set of experiments, ResNet-50 included as the weaker one. The rubric explicitly rewards listing experiments that worked less well.
- **Likely questions:**
  - *"Why not just report accuracy?"* Accuracy depends on the decision threshold and on how many cancers are in the set. ROC-AUC measures how well the model ranks malignant above benign, whatever the threshold, so it compares fairly across groups with different cancer rates.
  - *"Isn't the absence of a gap just small sample size?"* Partly possible. The intervals are about ±0.1, so we can rule out very large gaps (like the 27–36% drops reported on DDI) for this setup, but not small ones.
  - *"Why does dark skin score higher on Atlas?"* Most likely the disease mix: that group has more melanoma, which is visually distinctive. The case-mix analysis in B4 addresses this.
  - *"Why DINOv2?"* It was pretrained without labels on 142 million diverse images, so its features are more general than ImageNet-trained ResNet features. It was also the best performer here.

---

## B4: Mitigations and case-mix analysis (Dec 2)

### What happened
1. **Three fixes implemented** on DINOv2 ViT-S/14, everything else identical to the E1 baseline:
   - **E2, skin-tone color shift** (`src/data/skin_tone_aug.py`): each training image is converted to CIELAB color space, its skin tone is measured as the Individual Typology Angle (ITA) from the median lightness and yellowness, and the whole image is shifted so its tone lands on a randomly drawn ITA between −50 (dark) and +60 (very light). Applied to half of the training images. A uniform shift keeps the lesion's contrast with the skin around it.
   - **E3, balanced sampling:** each of 9 groups (3 skin-type groups × 3 labels) is drawn equally often. The 53 dark-skin malignant training images are therefore seen about 14 times per epoch instead of once.
   - **E4, Group DRO** (Sagawa et al. 2020): the model keeps a weight for each of the same 9 groups and raises the weight of whichever group currently has the highest loss (step size 0.01).
2. **Checks before training:**
   - The color conversion round-trips exactly.
   - **ITA measured on our photos tracks the Fitzpatrick labels**: median ITA 52 for FST 1, 30 for FST 2, 20, 10, −10, and −26 for FST 6. This validates using ITA to simulate skin types.
   - In a toy test, Group DRO raised the weight of an artificially hard group from 0.11 to 0.69.
   - The balanced sampler draws every cell 632–722 times per epoch.
3. **Case-mix analysis** (`src/evaluate.py`, evaluation only): restrict to tumor diagnoses that appear in both FST I–II and V–VI (10 diagnoses on Atlas, covering 91% and 96% of each group's tumors), then reweight the light-skin images so their disease mix matches the dark-skin group's (direct standardization).
4. **Training:** 9 runs (3 fixes × 3 seeds), about 8 minutes each, all finished without errors. Best checkpoints came from epochs 5–20 (validation AUC 0.853–0.908).
5. **Report:** `scripts/b4_report.py` writes the winner tables (`results/b4_winner_table.md` for Atlas, `results/b4_winner_table_test_internal.md` for the internal test) and Figure 3 (`results/figures/fig3_gap_by_method.{png,pdf}`, plus an `_test_internal` version).

### Case-mix result on the baselines (Atlas external test)

| Backbone | Raw gap | Case-mix-adjusted gap |
|---|---|---|
| ResNet-50 | −0.02 [−0.13, +0.11] | −0.14 [−0.30, +0.03] |
| DINOv2 ViT-S/14 | −0.04 [−0.12, +0.06] | −0.14 [−0.31, +0.02] |
| DINOv2 ViT-B/14 | −0.06 [−0.14, +0.02] | −0.18 [−0.37, −0.00] |

**Reading:** equalizing the disease mix does *not* reveal a hidden disadvantage for dark skin; the point estimates move further in dark skin's favor. But the adjusted estimate is **fragile**: after reweighting, the 197 light-skin tumors carry the information of about 61 images, and three benign images (two prurigo nodularis, one naevus comedonicus) carry 17% of the weight. Treat it as "no evidence of a hidden gap", not as "the model is better on dark skin".

### Results (malignant vs. benign ROC-AUC, mean of 3 seeds, 95% CI)

**External test (Atlas)** — the test the winner rule uses:

| Method | Overall AUC | Gap (I–II − V–VI) | Δ overall AUC vs. E1 | Δ \|gap\| vs. E1 |
|---|---|---|---|---|
| Baseline (E1) | 0.842 | −0.039 [−0.12, +0.06] | — | — |
| Color shift (E2) | 0.839 | −0.083 [−0.17, +0.01] | −0.003 [−0.015, +0.010] | +0.044 [−0.033, +0.088] |
| Balanced sampling (E3) | 0.848 | −0.074 [−0.16, +0.01] | +0.006 [−0.011, +0.024] | +0.035 [−0.040, +0.085] |
| Group DRO (E4) | 0.839 | −0.087 [−0.18, +0.01] | −0.003 [−0.018, +0.013] | +0.048 [−0.035, +0.096] |

**Internal test (DermaAmin):** gaps −0.025 (E1), −0.010 (E2), −0.021 (E3), −0.042 (E4); none significantly different from E1. Balanced sampling is the only fix that significantly improves overall AUC here (+0.015 [+0.001, +0.029]).

### What the results mean
1. **All three fixes are "free":** none lowers overall AUC by more than 0.5 points, so all pass the 2-point accuracy rule.
2. **None narrowed the skin-tone gap on Atlas.** All three moved it the *same direction*: dark-skin (V–VI) AUC up by about +0.02 to +0.03, light-skin (I–II) AUC down by about −0.01 to −0.02. Because the baseline was already slightly better on dark skin, pushing further toward dark skin makes the absolute gap bigger. That's the fixes doing what they're designed to do (shift effort toward dark-skin images) in a setting where there was no dark-skin deficit to repair.
3. **No change is statistically significant.** Every Δ |gap| confidence interval includes zero. With 79 dark-skin tumors in the Atlas test set, the study can detect a change of roughly ±0.08 AUC in the gap, not smaller.
4. **No winner (decided Dec 2).** A fix only wins if it also beats the baseline's gap, and none did. Balanced sampling (E3) had the smallest gap among the fixes and the best overall AUC, so it's the safest choice, but it is not a winner. E5 (combining fixes) was cut for the same reason: there was no improvement to combine.
5. **Case-mix-adjusted gaps** are similar for every method (−0.14 to −0.21, all CIs touching or crossing zero): no fix reveals or creates a hidden dark-skin deficit.

### Why
- **Same groups for E3 and E4** (skin type × label) so the two fixes differ only in *how* they up-weight rare groups (resampling images vs. reweighting the loss), not *which* groups.
- **Direct standardization toward the dark-skin mix** because the dark-skin group is small; reweighting it would make the estimate even noisier.
- **Paired comparisons:** every method is scored on the same 1,000 bootstrap resamples, so differences from the baseline cancel out the shared test-set noise. That's why the Δ columns have much narrower CIs than the raw gaps.

### For the presentation
- **Headline:** "In a setting with no measurable skin-tone gap, three standard fixes cost nothing in accuracy but don't make performance more equal; they all shift performance toward darker skin." That is an honest, specific result, and the rubric explicitly rewards reporting experiments that didn't work.
- **Figure 3** is your main Results figure: gap on the left, overall accuracy on the right, baseline in grey.
- The ITA-vs-Fitzpatrick check is a nice, simple validation to show: the color measure the augmentation uses really does track dermatologist skin-type labels.
- **Practical takeaway for clinicians:** measure the gap on *your* data before applying a fix. Applied blindly, a fairness fix can overshoot.
- **Likely questions:**
  - *"So which method should I use?"* None of them changed the gap significantly. If you need one, balanced sampling: it never hurt and slightly improved overall accuracy (significantly on the internal test).
  - *"Why didn't they work?"* There was no measurable dark-skin deficit to fix in this data with this backbone (see B3). The fixes still did shift performance toward dark skin, which is evidence they work as designed.
  - *"Is the study big enough?"* It can rule out large changes (about ±0.08 in the gap) but not small ones; that's a limitation to state openly, and DDI would add data.
  - *"Doesn't darkening a photo just look like bad lighting?"* Partly. A color shift can't change texture or how a lesion's appearance changes on darker skin; that limitation is why generative approaches (Ktena et al. 2024) exist, and they're the stretch goal.

---

## B5: Grad-CAM explanations (Dec 2)

### What happened
1. **Grad-CAM for the vision transformer** (`scripts/fig_gradcam.py`, no new dependency). For each image, it computes which 14×14-pixel patches pushed the model toward "malignant", using gradients of the malignant score.
   - **First attempt gave blank maps.** DINOv2 classifies from a single summary token (CLS), so the last block's patch outputs never affect the prediction and get zero gradient. The standard fix for ViTs is to read the patches *entering* the last block's attention, which does feed the summary token. After that the maps worked.
   - The recomputed P(malignant) matches the saved predictions exactly, so the figure shows the same model the results came from.
2. **Figure 4** (`results/figures/fig4_gradcam.{png,pdf}`): baseline E1, seed 0, on Atlas malignant tumors. For light (FST I–II) and dark (FST V–VI) skin: the 2 most confident correct calls and the 2 most confident misses. Picked by script; the cases are listed in `results/fig4_gradcam_cases.csv`.

3. **Quantitative check** (`scripts/gradcam_center.py`): for all 230 Atlas malignant tumors on light or dark skin, the share of each heatmap that falls in the central square covering half the image. A heatmap spread evenly scores 0.5. Atlas photos usually frame the lesion in the center, so a higher share roughly means "looking at the lesion". Results are in `results/gradcam_center_summary.md`:

| Subset | FST I–II | FST V–VI | Difference |
|---|---|---|---|
| All malignant | 0.76 (n=174) | 0.71 (n=56) | +0.05 [−0.01, +0.10] |
| Correct calls | 0.85 (n=83) | 0.77 (n=26) | +0.08 [+0.00, +0.17] |
| Misses | 0.69 (n=91) | 0.67 (n=30) | +0.01 [−0.05, +0.08] |

### What the figure shows
- **Correct calls on light skin** focus on the lesion: the crusted center of each squamous cell carcinoma.
- **Correct calls on dark skin** are mixed: the squamous cell carcinoma map sits on the lesion, but the melanoma map is spread across the surrounding skin and image edges. The model got it right, but not obviously for the right reason.
- **Misses** have scattered maps with no clear focus, on both skin types. One light-skin "miss" is a child's face labeled squamous cell carcinoma (likely a rare genetic condition, or a label error); the model's evidence sits on the clothing at the bottom.
- With 8 images the figure is **illustration**; the quantitative check adds two measured findings:
  1. **Correct calls focus on the center much more than misses** (0.85 vs. 0.69 on light skin). When the model looks at the lesion, it tends to be right.
  2. **On dark skin, even correct calls are less centered** (0.77 vs. 0.85). The difference only just clears zero, comes from one seed, and is one of three comparisons, so call it a *signal worth checking*, not a finding. It fits the melanoma example in the figure.
- **Limits:** "center" stands in for "lesion" because there are no lesion outlines; if dark-skin photos frame lesions differently, that alone could explain the gap.

### Why
- **Grad-CAM** because it's class-specific (it answers "why malignant?"), it's the method cited in the plan, and it needs no extra library.
- **Fixed selection rule** so nobody can say the examples were cherry-picked to tell a story.
- **Most confident cases** because they show the model's clearest behavior; borderline cases tend to give noisy maps.

### For the presentation
- **Where it goes:** Figure 4 is the Discussion figure. Use it to show the model *can* focus on lesions, and that its failures, and some of its successes, rely on surrounding skin or background.
- **Point at the melanoma example:** a correct answer for a doubtful reason is the kind of shortcut that can break on a new hospital's photos. That's why external testing matters.
- **Likely questions:**
  - *"Are these representative?"* No, and the caption says so: they are the most confident cases, picked by a fixed rule, and 8 images can't show a trend.
  - *"Why is P(malignant) 1.00 or 0.00?"* The model is very confident on these extreme cases by design of the selection rule. Overall calibration wasn't tuned (no threshold tuning on test data).
  - *"Is the child photo appropriate?"* It's a published atlas image with the eyes masked, part of the public dataset, and the fixed rule picked it. We kept it (decided Dec 2) because it shows a real issue: likely label noise in the data.
  - *"Does the model look at different things on dark skin?"* Possibly: correct calls on dark skin put less of their evidence on the image center (0.77 vs. 0.85). It's a weak signal (one seed, a rough proxy for the lesion), and it doesn't show up as an accuracy gap.

---

## B6: Poster (Dec 2–3, closed)

### What happened (so far)
1. **Figure 2, the pipeline diagram** (`scripts/fig_pipeline.py`): data → split by website → DINOv2 + one fix → per-skin-type evaluation. Counts are read from the split files, so the figure can't drift from the data.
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
- **DDI** is described as requested but not granted. If access arrives before Dec 15, the evaluation can be rerun on DDI without retraining and the text updated.
- **Poster feedback (Dec 9)** should be folded in before submission.
- **AI disclosure:** check that the wording in Group Member Roles matches the course's AI policy.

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
