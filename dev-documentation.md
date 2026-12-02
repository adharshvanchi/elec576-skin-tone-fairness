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

## What comes next (B4, Dec 2–5)

ViT-S/14 with three fixes (3 seeds each), plus a case-mix-adjusted gap:
- **E2:** skin-tone color shift in CIELAB space, toward a random Individual Typology Angle, applied to 50% of training images
- **E3:** balanced sampling over 9 groups (skin type × label)
- **E4:** Group DRO over the same 9 groups
- **E5:** best combination, only if time allows

Output: winner table, Figure 3 (gap by method), failed-run log.

---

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
