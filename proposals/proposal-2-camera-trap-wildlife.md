# Few-Shot Adaptation of Wildlife Classifiers to New Camera-Trap Sites

**ELEC 576 Project Proposal**
**Team:** [Member A], [Member B] — [University]

> **Before submitting:** one team member must submit the team member names in the Google Form (https://forms.gle/uuRbUffwjwAFYtrs5) — this is 5 points of the proposal grade.

---

## Abstract

Ecologists place motion-triggered "camera traps" in forests and savannas to monitor wildlife, and these cameras now produce millions of photos per project — far more than people can label by hand. Deep learning can identify species automatically, but a model trained on photos from one set of cameras often performs poorly when moved to a new location, because the background, lighting, vegetation and local species all change. Today, fixing this usually means labeling thousands of new images. In this project we ask: **how few labeled photos from a new camera are needed to make a model work there?** Using the public iWildCam benchmark, which splits cameras so that test locations are never seen in training, we will compare three strategies built on large pretrained vision models (CLIP, BioCLIP and DINOv2): using the model with no new labels, training only a small output layer, and lightweight few-shot adaptation with 5–50 labeled images from each new site. We will measure how accuracy improves as more site-specific labels are added and build a tool that lets a researcher label a handful of images from a new camera and then automatically sort the rest, filtering out empty frames. Success means recovering most of the accuracy of full retraining with only a few dozen labels per site.

---

## Background and Motivation

### The problem
A species classifier trained on cameras A, B, C must be deployed at a new camera D. Accuracy at D drops because of **distribution shift** — the images at D look systematically different. We want a method that adapts the model to D using as few labeled images from D as possible.

### Background for non-specialists
- **Camera traps** are weatherproof cameras triggered by motion or heat. They are a primary tool for estimating animal populations, tracking endangered species and studying behavior [1, 2]. Large projects collect millions of images, and a large fraction show no animal at all (triggered by wind or vegetation).
- **Automatic identification.** Deep networks can label species in camera-trap images with high accuracy when trained and tested on the same cameras [3, 4].
- **Distribution shift.** Beery et al. showed that these models fail badly at camera locations not seen during training — they learn to use the background as a shortcut [5]. The WILDS benchmark formalized this with iWildCam, where test cameras are entirely new [6, 7].
- **Foundation models** such as CLIP [8], DINOv2 [9] and the biology-specific BioCLIP [10] are pretrained on hundreds of millions of images and can be adapted to new tasks with few labels.

### Previous work and the gap
- Large-scale classifiers [3, 4] and detection pipelines such as MegaDetector [11] are widely used, but assume either the same cameras or a generic "animal vs. empty" task.
- WILDS [6] benchmarks *zero-label* generalization to new cameras, and methods such as robust fine-tuning (WiSE-FT) [12] and linear-probe-then-fine-tune (LP-FT) [13] improve out-of-distribution accuracy. These assume **no** labels from the new site.
- Few-shot learning methods (e.g., prototypical networks [14]) are typically evaluated on curated benchmarks rather than realistic per-site ecological deployment.

**Gap our project addresses:** In practice, an ecologist *can* label a few images from each new camera. There is little published guidance on **how many site-specific labels are needed and which adaptation strategy makes the best use of them** when starting from modern foundation models. We will produce label-efficiency curves (accuracy vs. labels per site) on iWildCam's unseen cameras, comparing zero-shot, linear probing, prototype-based adaptation and lightweight fine-tuning.

### Why it matters
Biodiversity is declining rapidly and monitoring is the bottleneck for conservation decisions [2]. Projects often run dozens to hundreds of cameras; if each new site needs thousands of labels, automation is not practical. A method that works with a few dozen labels per site would make automated monitoring affordable for small conservation groups.

### Novel application of deep learning
Applying foundation-model few-shot adaptation to the per-site deployment workflow of ecology — with a realistic label budget and an end-to-end tool — is a new application that differs from standard benchmark-accuracy studies.

*Planned Figure 1:* the same species photographed at two different cameras (showing background shift), plus a diagram of the "label a few → adapt → sort the rest" workflow.

---

## Proposed Experimentation and Implementation

### Dataset
**iWildCam 2020 (WILDS version)** [6, 7]: about 200,000 labeled camera-trap images from several hundred camera traps, with 182 species classes. WILDS provides official splits where validation and test cameras do **not** appear in training. It is public and installed with `pip install wilds` (≈11 GB download). Evaluation follows WILDS: macro-F1 (treats rare species fairly) and accuracy.

**Few-shot protocol we will build on top of it:** for each test camera, sample *k* ∈ {0, 5, 10, 25, 50} labeled images as the "support set" and evaluate on the remaining images from that camera. Hyperparameters are chosen using the official OOD **validation** cameras only, so the test cameras remain untouched. Each setting is repeated with several random seeds.

### Design requirements
1. **Label efficiency:** reach a large fraction (target ≥ 80%) of the macro-F1 of a model fine-tuned with all available labels, using ≤ 50 labels per new site.
2. **Speed:** adapting to a new site must take minutes on one GPU (or a laptop CPU for prototype methods).
3. **Rare species:** report per-class performance, since rare and endangered species matter most.
4. **Empty-frame filtering:** reliably discard images without animals.
5. **Reproducibility:** fixed seeds, released splits and code.

### Initial architecture and design plans
- **Backbones (frozen or lightly tuned):** CLIP ViT-B/16 [8], BioCLIP [10], DINOv2 ViT-B/14 [9]; ResNet-50 ERM baseline from WILDS for reference.
- **Adaptation strategies:**
  1. *Zero-shot:* CLIP/BioCLIP with species-name text prompts (no site labels).
  2. *Global linear probe:* classifier trained on training cameras' features, applied to the new site.
  3. *Prototype adaptation:* update class prototypes (mean feature per class) with the *k* new-site labels, blended with global prototypes [14].
  4. *Lightweight fine-tuning:* adapt only the head or small adapter/LoRA layers on the support set, with WiSE-FT-style weight averaging to avoid overfitting [12].
- **Empty-frame filter:** MegaDetector [11] or a binary head on the same features.
- **Demo:** Streamlit/Gradio tool — upload a folder from a new camera, label a few suggested images, get species counts and a filtered gallery.

### Step-by-step plan and measures of success
| Stage | Dates | Work | Measure of success |
|---|---|---|---|
| 1. Data and baselines | Nov 14–19 | Download iWildCam via WILDS; reproduce ERM baseline numbers; extract and cache features for all backbones | Baseline macro-F1 within a few points of published WILDS numbers; features cached |
| 2. Zero-label methods | Nov 19–23 | Zero-shot CLIP/BioCLIP; global linear probe | Table of OOD macro-F1 for each backbone |
| 3. Few-shot protocol | Nov 23–29 | Implement per-site support/query sampling; prototype and fine-tune adaptation for k = 5–50 | Label-efficiency curves with error bars; at least one method clearly improves over zero-label baseline at k = 10 |
| 4. Analysis | Nov 29–Dec 3 | Per-species results, failure cases, effect of site similarity | Figures showing which species/sites benefit; documented failed attempts |
| 5. Demo | Nov 30–Dec 5 | Folder-upload tool with empty filtering and active "label these images" suggestions | Demo runs end-to-end on a held-out camera |
| 6. Poster | Dec 3–8 | Figures and rehearsal | Poster submitted Dec 8 |
| 7. Report | Dec 9–15 | Feedback, IEEE report, GitHub release | Report submitted Dec 15 |

### Team member responsibilities
| Member | Responsibilities |
|---|---|
| **[Member A]** | Data loading, WILDS baseline reproduction, feature extraction/caching, few-shot evaluation protocol and statistics |
| **[Member B]** | Zero-shot prompts, prototype and fine-tuning adaptation methods, empty-frame filter, demo application |
| **Shared** | Literature review, analysis figures, poster, report |

*(If working solo, the lightweight fine-tuning method becomes a stretch goal; prototype adaptation is the core method.)*

---

## Feasibility and Limitations

### Endpoint and why we stop there
We stop at a **benchmark study plus a working prototype tool** on iWildCam. We will not field-deploy the tool or collect new camera data, which would require partnerships with ecologists and a longer timeline. Caching frozen features makes most experiments cheap, which is why this scope fits one GPU and four weeks.

### Expected challenges and initial solutions
- **Large dataset (~11 GB, ~200k images)** → extract features once and cache them; most experiments run on cached features.
- **Severe class imbalance and rare species** → use macro-F1, class-balanced sampling and per-class reporting.
- **Some test cameras have very few images or species** → only include cameras with enough images for a support/query split; report how many were excluded.
- **Few-shot results are noisy** → repeat with multiple random support sets and report mean ± standard deviation.
- **Temporal correlation** (burst images of the same animal) → sample support and query from different sequences/days to avoid leakage.

### Limitations still to investigate
- Whether iWildCam's sequence/time metadata is complete enough to prevent support/query leakage for every camera.
- Whether species-name text prompts work for CLIP on rare or locally named species, or whether BioCLIP's taxonomic names are needed.
- How results depend on *which* images are labeled (random vs. actively chosen) — we may only partially explore active selection.
- Whether findings transfer to other camera-trap datasets (e.g., different continents), which we will not test.

---

## Potential Impact
- **Conservation and ecology:** lowers the cost of automated wildlife monitoring for small organizations, enabling faster population estimates and anti-poaching alerts.
- **Other deployment-shift problems:** the same "label a few at each new site" setting applies to medical scanners at new hospitals, agricultural sensors on new farms and industrial inspection on new production lines.
- **Foundation-model evaluation:** label-efficiency curves offer a practical way to compare foundation models for scientific domains.
- **Human-in-the-loop AI:** the demo illustrates a workflow where experts guide the model with minimal effort.

---

## References
[1] A. F. O'Connell, J. D. Nichols, and K. U. Karanth, Eds., *Camera Traps in Animal Ecology: Methods and Analyses*. Springer, 2011.

[2] D. Tuia *et al.*, "Perspectives in machine learning for wildlife conservation," *Nature Communications*, vol. 13, 792, 2022.

[3] M. S. Norouzzadeh *et al.*, "Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning," *Proc. National Academy of Sciences*, vol. 115, no. 25, pp. E5716–E5725, 2018.

[4] M. A. Tabak *et al.*, "Machine learning to classify animal species in camera trap images: Applications in ecology," *Methods in Ecology and Evolution*, vol. 10, no. 4, pp. 585–590, 2019.

[5] S. Beery, G. Van Horn, and P. Perona, "Recognition in terra incognita," in *Proc. ECCV*, 2018.

[6] P. W. Koh *et al.*, "WILDS: A benchmark of in-the-wild distribution shifts," in *Proc. ICML*, 2021.

[7] S. Beery, E. Cole, and A. Gjoka, "The iWildCam 2020 competition dataset," arXiv:2004.10340, 2020.

[8] A. Radford *et al.*, "Learning transferable visual models from natural language supervision," in *Proc. ICML*, 2021.

[9] M. Oquab *et al.*, "DINOv2: Learning robust visual features without supervision," *Transactions on Machine Learning Research*, 2024 (arXiv:2304.07193).

[10] S. Stevens *et al.*, "BioCLIP: A vision foundation model for the tree of life," in *Proc. IEEE/CVF CVPR*, 2024.

[11] S. Beery, D. Morris, and S. Yang, "Efficient pipeline for camera trap image review," arXiv:1907.06772, 2019.

[12] M. Wortsman *et al.*, "Robust fine-tuning of zero-shot models," in *Proc. IEEE/CVF CVPR*, 2022.

[13] A. Kumar, A. Raghunathan, R. Jones, T. Ma, and P. Liang, "Fine-tuning can distort pretrained features and underperform out-of-distribution," in *Proc. ICLR*, 2022.

[14] J. Snell, K. Swersky, and R. Zemel, "Prototypical networks for few-shot learning," in *Proc. NeurIPS*, 2017.
