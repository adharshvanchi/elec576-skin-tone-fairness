# Closing the Skin-Tone Gap in AI Skin-Lesion Triage

**ELEC 576 Project Proposal**

**Ramadharsh Vanchinathan** — Rice University

---

## Abstract

Skin cancer is the most common cancer in the United States, and smartphone apps that use deep learning to flag suspicious skin lesions are becoming widely available. However, the images used to train these systems come overwhelmingly from patients with light skin, and recent studies show that the models are measurably less accurate on darker skin. This means the people already underserved by dermatology may get the least reliable results from AI tools. In this project I will (1) measure how a modern image model's accuracy changes across six skin-tone groups using a public, skin-tone-labeled clinical image dataset, and (2) compare practical fixes that can be applied with a single consumer GPU: skin-tone-aware color augmentation and group-balanced training, with synthetic darker-skin images from a diffusion model as a stretch goal. I will evaluate on an independent, biopsy-confirmed test set that the models never see during training. Finally, I will package the best model into a web demo that returns a risk estimate, highlights the image region driving the prediction, and warns the user when an image looks unlike the training data. Success means shrinking the accuracy gap between the lightest and darkest skin-tone groups without lowering overall accuracy.

---

## Background and Motivation

### The problem
Given a photograph of a skin lesion, I want a model that estimates whether it is malignant, and that does so **equally well for every skin tone**. Today's models do not: their accuracy drops on darker skin.

### Background for non-specialists
- **Skin-lesion classification.** Dermatologists diagnose many conditions by eye. In 2017, a deep convolutional neural network trained on ~130,000 images matched board-certified dermatologists at separating malignant from benign lesions [1]. Since then, large public image collections such as the International Skin Imaging Collaboration (ISIC) archive [2, 3, 4] have driven rapid progress.
- **Fitzpatrick skin type (FST).** Dermatologists describe skin tone on a six-point scale, from type I (very light, always burns) to type VI (very dark, never burns). It is the standard way skin-tone diversity is reported in dermatology datasets.
- **Why models fail on darker skin.** A deep network learns from the examples it sees. If almost all training images show light skin, the model learns patterns (e.g., the color contrast of a lesion against pale skin) that do not transfer to darker skin. This was predicted early [5] and has since been measured directly.

### Previous work and the gap
- **Groh et al. (2021)** released **Fitzpatrick17k**, 16,577 clinical images of 114 skin conditions labeled by FST, and showed that models trained on one range of skin types are less accurate on the others [6]. Most of its images are of lighter skin.
- **Daneshjou et al. (2022)** released the **Diverse Dermatology Images (DDI)** dataset: 656 biopsy-confirmed images with balanced representation of FST I–II, III–IV and V–VI. Published state-of-the-art dermatology models lost 27–36% of their reported ROC-AUC on DDI and performed worst on dark skin tones [7].
- **Kinyanjui et al. (2020)** showed that the ISIC 2018 and SD-198 benchmarks under-represent darker skin tones, using the individual typology angle as a skin-tone proxy [8].
- **Ktena et al. (2024)** showed that diffusion-generated training images can improve the fairness of medical classifiers, including in dermatology, using large-scale compute and data [9].
- **General methods** for training under group imbalance exist, such as group distributionally robust optimization (Group DRO) [10], but they have not been systematically compared against simple augmentation on skin-tone fairness using modern self-supervised vision transformers.

**Gap this project addresses:** The disparity is well documented, but there is no clear, reproducible comparison of *low-cost* mitigations (skin-tone color augmentation, group-balanced sampling, Group DRO) applied to *modern pretrained backbones* such as DINOv2 [11] and validated on an *external*, biopsy-confirmed, skin-tone-balanced test set (DDI). I will produce that comparison and show which fixes actually transfer to an independent dataset — something a clinic, app developer or student could reproduce with a single consumer GPU.

### Why it matters
Melanoma on darker skin is often diagnosed later and has worse survival outcomes. If consumer or clinical AI triage tools are less reliable on darker skin, they risk widening existing health disparities instead of narrowing them. A tool that is accurate *and* fair, and that tells the user when it is uncertain, is a prerequisite for responsible deployment.

### Novel application of deep learning
This project combines fairness-aware training, interpretability and out-of-distribution (OOD) detection in a single deployable triage tool, and evaluates it on an external test set stratified by skin tone.

---

## Proposed Experimentation and Implementation

### Datasets
| Dataset | Role | Size | Labels | How obtained |
|---|---|---|---|---|
| **Fitzpatrick17k** [6] | Training / validation / internal test | 16,577 clinical images, 114 conditions | FST I–VI; benign / malignant / non-neoplastic | Public annotation CSV on GitHub with image source URLs; full image set available from the authors on request |
| **DDI** [7] | Held-out external test set only | 656 images from 570 patients (208 FST I–II, 241 FST III–IV, 207 FST V–VI) | Biopsy-confirmed benign / malignant | Stanford AIMI Shared Datasets portal after registering and accepting a non-commercial research-use agreement |
| **ISIC 2019/2020** [2, 4] | Optional pretraining (stretch goal) | 25,331 (2019) and 33,126 (2020) dermoscopic training images | Diagnosis; no FST labels | Public download from the ISIC Challenge website (CC BY-NC) |

DDI is never used for training or model selection, so it gives an honest estimate of generalization to new patients and photo conditions.

### Design requirements
1. **Accuracy:** overall performance at least as good as a standard fine-tuned baseline (balanced accuracy and ROC-AUC for malignant vs. not malignant).
2. **Fairness:** reduce the gap in ROC-AUC / balanced accuracy between the lightest (FST I–II) and darkest (FST V–VI) groups on both the Fitzpatrick17k test split and DDI.
3. **External validity:** improvements must hold on DDI, not just the internal split.
4. **Interpretability:** a visual explanation of which image region drove the prediction (Grad-CAM [12] or attention maps).
5. **Safety:** flag images that look unlike the training data rather than give a confident wrong answer.
6. **Feasibility:** each training run fits in 8 GB of GPU memory (NVIDIA RTX 4060) and completes in a few hours.

### Initial architecture and design plans
- **Prediction task:** malignant vs. not malignant for evaluation on DDI. Whether to train directly on this binary label or on Fitzpatrick17k's three-way label (then collapse to binary) will be decided after reviewing how its labels map onto DDI's.
- **Candidate backbones:** ImageNet-pretrained ResNet-50 and DINOv2 ViT-S/14 or ViT-B/14 [11], fine-tuned with a linear or small MLP head. The backbone(s) carried forward will be chosen after the baseline stage based on validation performance and memory limits.
- **Mitigations to compare:**
  1. *Baseline:* standard fine-tuning with ordinary augmentation (flip, crop, rotation).
  2. *Skin-tone color augmentation:* random shifts in hue/brightness in a perceptual color space (e.g., CIELAB / individual typology angle) to simulate a range of skin tones.
  3. *Group-balanced sampling* and *Group DRO* [10], using FST as the group label.
  4. *Stretch goal — diffusion augmentation:* generate darker-skin training images with a latent diffusion model [13], filtered for quality.
- **OOD warning:** maximum softmax probability and/or a Mahalanobis-distance score on backbone features.
- **Demo:** Streamlit app — upload a photo → risk estimate, Grad-CAM heatmap, confidence/OOD warning, and a reminder that it is not a diagnosis.

### Step-by-step plan and measures of success
| Stage | Dates | Work | Measure of success |
|---|---|---|---|
| 1. Data | Nov 18–21 | Request DDI access; download Fitzpatrick17k; remove unavailable or duplicate images; build splits stratified by FST and diagnosis; review label mapping | Usable image count and split statistics reported; label-mapping decision recorded; DDI access requested |
| 2. Baseline | Nov 21–25 | Fine-tune candidate backbones; per-FST evaluation on internal test (and DDI once access is granted) | Per-group gap measured and plotted; backbone choice recorded |
| 3. Mitigations | Nov 25–Dec 1 | Color augmentation, balanced sampling, Group DRO; ablation table | At least one method reduces the FST I–II vs. V–VI gap on DDI without lowering overall ROC-AUC by more than 1–2 points; failed methods documented |
| 4. Demo | Dec 1–4 | Streamlit app with Grad-CAM and OOD warning | Demo runs end-to-end; OOD score separates out-of-distribution images from in-distribution ones (AUROC reported) |
| 5. Poster | Dec 4–8 | Figures, rehearsal | Poster submitted Dec 8; presented Dec 9 |
| 6. Stretch | If time allows | Diffusion-generated darker-skin images; ISIC pretraining | Report whether synthetic data helps (a negative result is acceptable and will be analyzed) |
| 7. Report | Dec 9–15 | Incorporate feedback, write IEEE report, publish code | Report submitted Dec 15 with public GitHub link |

### Team member responsibilities
This is a solo project. **Ramadharsh Vanchinathan** is responsible for all tasks: literature review, data pipeline and splits, model training and evaluation, fairness mitigations, interpretability and OOD detection, the Streamlit demo, the poster and the final report.

---

## Feasibility and Limitations

### Endpoint and why it stops there
The endpoint is a **research prototype and comparison study**, not a clinically validated device. The project stops at offline evaluation plus a demo because clinical validation requires prospective patient data, IRB approval and dermatologist review, which are out of scope for a one-month course project. Diffusion augmentation is a stretch goal because generating and filtering synthetic images is compute- and time-intensive on a single 8 GB GPU.

### Expected challenges and initial solutions
- **Unavailable image links in Fitzpatrick17k** → download early, log missing files, request the full image set from the authors if many are missing, and report the final dataset size.
- **Data quality issues:** a later audit found duplicates, erroneous images and some incorrect labels in Fitzpatrick17k, and released a cleaned version (Fitzpatrick17k-C) [14] → evaluate whether to use the cleaned split; at minimum, deduplicate before splitting to avoid train/test leakage.
- **DDI access delay** → request immediately; meanwhile, use a held-out FST V–VI subset of Fitzpatrick17k as a temporary external test.
- **Small number of FST V–VI training images** → balanced sampling; report confidence intervals via bootstrapping.
- **Domain shift between datasets** (different cameras, lighting) → expected; it will be reported explicitly rather than hidden.
- **Limited GPU memory (8 GB)** → mixed precision, smaller batch sizes with gradient accumulation, and the smaller ViT-S backbone if needed.

### Limitations still to investigate
- **Label noise:** Fitzpatrick17k FST labels were assigned by annotators from images, not measured, and may be inconsistent [14]; I need to estimate how much this affects per-group metrics.
- **Label mismatch:** Fitzpatrick17k's three-way label and DDI's benign/malignant label do not map perfectly; the mapping must be verified per condition.
- **Statistical power:** DDI is small (656 images), so small differences between methods may not be statistically significant.
- **Synthetic image realism (stretch goal):** it is uncertain whether an off-the-shelf diffusion model can render realistic lesions on darker skin without altering the lesion itself.

---

## Potential Impact
- **Health equity:** a reproducible recipe for auditing and reducing skin-tone bias could be applied by developers of consumer skin-check apps and clinical decision-support tools.
- **Other medical imaging fields:** the same issues (under-represented groups, small external test sets) appear in radiology, ophthalmology and pathology; the comparison of low-cost mitigations transfers directly.
- **Synthetic data research:** evidence on when synthetic data helps or hurts fairness informs the broader debate about training on generated data.
- **Responsible AI deployment:** pairing predictions with explanations and out-of-distribution warnings is a template for safer consumer health AI.

---

## References
[1] A. Esteva, B. Kuprel, R. A. Novoa, J. Ko, S. M. Swetter, H. M. Blau, and S. Thrun, "Dermatologist-level classification of skin cancer with deep neural networks," *Nature*, vol. 542, pp. 115–118, 2017.

[2] N. Codella *et al.*, "Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC)," arXiv:1902.03368, 2019.

[3] P. Tschandl, C. Rosendahl, and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, 180161, 2018.

[4] V. Rotemberg *et al.*, "A patient-centric dataset of images and metadata for identifying melanomas using clinical context," *Scientific Data*, vol. 8, 34, 2021.

[5] A. S. Adamson and A. Smith, "Machine learning and health care disparities in dermatology," *JAMA Dermatology*, vol. 154, no. 11, pp. 1247–1248, 2018.

[6] M. Groh, C. Harris, L. Soenksen, F. Lau, R. Han, A. Kim, A. Koochek, and O. Badri, "Evaluating deep neural networks trained on clinical images in dermatology with the Fitzpatrick 17k dataset," in *Proc. IEEE/CVF CVPR Workshops*, 2021.

[7] R. Daneshjou *et al.*, "Disparities in dermatology AI performance on a diverse, curated clinical image set," *Science Advances*, vol. 8, no. 32, eabq6147, 2022.

[8] N. M. Kinyanjui, T. Odonga, C. Cintas, N. C. F. Codella, R. Panda, P. Sattigeri, and K. R. Varshney, "Fairness of classifiers across skin tones in dermatology," in *Proc. MICCAI*, 2020.

[9] I. Ktena *et al.*, "Generative models improve fairness of medical classifiers under distribution shifts," *Nature Medicine*, vol. 30, pp. 1166–1173, 2024.

[10] S. Sagawa, P. W. Koh, T. B. Hashimoto, and P. Liang, "Distributionally robust neural networks for group shifts: On the importance of regularization for worst-case generalization," in *Proc. ICLR*, 2020.

[11] M. Oquab *et al.*, "DINOv2: Learning robust visual features without supervision," *Transactions on Machine Learning Research*, 2024 (arXiv:2304.07193).

[12] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, 2017.

[13] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, "High-resolution image synthesis with latent diffusion models," in *Proc. IEEE/CVF CVPR*, 2022.

[14] K. Abhishek, A. Jain, and G. Hamarneh, "Investigating the quality of DermaMNIST and Fitzpatrick17k dermatological image datasets," arXiv:2401.14497, 2024.
