# Cloud-Proof Flood Mapping: Transferring Geospatial Foundation Models to Satellite Radar

**ELEC 576 Project Proposal**
**Team:** [Member A], [Member B] — [University]

> **Before submitting:** one team member must submit the team member names in the Google Form (https://forms.gle/uuRbUffwjwAFYtrs5) — this is 5 points of the proposal grade.

---

## Abstract

Floods are among the most frequent and costly natural disasters, and the share of the world's population exposed to them is growing. During a flood, emergency responders need maps of where the water is, and satellites are the fastest way to get them. Ordinary optical satellite images, however, are often useless during floods because storms bring thick cloud cover. Radar satellites such as Sentinel-1 can see through clouds and at night, but radar images are noisy and hard to interpret. In this project we will train deep learning models to map flood water from radar images, using the public Sen1Floods11 dataset of hand-labeled flood events from six continents. We will compare a standard segmentation network trained from scratch with a large geospatial "foundation model" that was pretrained only on optical imagery, and test whether its knowledge transfers to radar. We will also measure how much adding optical data helps when it is available, and how well each model generalizes to a flood event in a country it has never seen. The final product is an interactive map that shows predicted flood extent for a chosen area. Success means beating classical radar thresholding and producing reliable maps on unseen flood events using radar alone.

---

## Background and Motivation

### The problem
Given a Sentinel-1 radar image of an area during a flood, produce a pixel-by-pixel map labeling each 10 m pixel as **water** or **not water** — accurately, in places the model was never trained on, and without depending on cloud-free optical images.

### Background for non-specialists
- **Why satellites:** after a flood, ground surveys are slow and dangerous. Satellite flood maps guide rescue, aid distribution and insurance assessment. Analysis of satellite records shows that the population living in flood-affected areas grew substantially between 2000 and 2015 [1].
- **Optical vs. radar:** optical satellites (like Sentinel-2) take color photographs and cannot see through clouds. **Synthetic aperture radar (SAR)** satellites (like Sentinel-1 [2]) send microwave pulses and measure the echo; this works through clouds, rain and darkness. Calm water reflects radar away from the satellite, so it looks dark — but so do roads, shadows and some fields, which causes errors.
- **Classical approach:** set a brightness threshold on the radar image (e.g., Otsu's method [3]) and call everything darker "water" [4]. It is fast but fails in cities, vegetation and rough water.
- **Deep learning approach:** semantic segmentation networks such as U-Net [5] learn to label every pixel from examples, using spatial context instead of brightness alone.
- **Geospatial foundation models:** models like Prithvi [6, 7] are pretrained on huge amounts of unlabeled satellite imagery and can be fine-tuned for many tasks with few labels — but Prithvi was pretrained on **optical** (Harmonized Landsat–Sentinel-2) bands, not radar.

### Previous work and the gap
- **Sen1Floods11** [8] introduced a global benchmark and showed fully convolutional networks outperform thresholding on Sentinel-1.
- Konapala et al. [9] compared SAR-only, optical-only and fused inputs for flood mapping and found fusion helps.
- WorldFloods [10] trained flood segmentation on optical data for onboard satellite processing — useful but limited by clouds.
- The Prithvi paper [6] fine-tuned on Sen1Floods11 using **optical** bands and reported strong results.

**Gap our project addresses:** It is not established whether a foundation model pretrained only on optical imagery provides a useful starting point for **radar-only** flood mapping — the scenario that matters most when clouds block optical sensors — or how such models generalize to an **unseen flood event** compared with a U-Net trained from scratch and classical thresholding. We will measure this transfer directly, including input-adaptation strategies for feeding 2-band radar into a 6-band optical model.

### Why it matters
Flood response happens in the first hours to days, exactly when cloud cover is worst. Reliable radar-only flood maps that work in new regions without retraining would improve disaster response worldwide, especially in countries with little labeled data.

### Novel application of deep learning
Cross-modal transfer of an optical-pretrained geospatial foundation model to SAR flood segmentation, evaluated on a held-out country, is a new application of foundation models to an important disaster-response problem.

*Planned Figure 1:* the same flood scene in optical (clouded) vs. radar images, with the hand-labeled water mask.

---

## Proposed Experimentation and Implementation

### Dataset
**Sen1Floods11** [8] — public on Google Cloud Storage (`gs://sen1floods11`, ≈14 GB; downloadable with `gsutil`, no account approval required).
- **446 hand-labeled 512×512 chips** from **11 flood events** across six continents, each with co-registered Sentinel-1 (VV, VH polarization) and Sentinel-2 (13 bands) images and water masks.
- **~4,800 weakly labeled chips** (labels from automated algorithms) for optional extra training.
- **Official splits** including a held-out **Bolivia** event that tests generalization to an unseen country.
- Metrics: intersection-over-union (IoU) for the water class, F1, and omission/commission error.

### Design requirements
1. **Accuracy:** water IoU on the test set clearly above Otsu thresholding on SAR.
2. **Generalization:** report performance on the unseen Bolivia event separately.
3. **Radar-only mode:** the main model must work with Sentinel-1 alone; optical input is an optional enhancement.
4. **Efficiency:** fine-tuning fits on one GPU in a few hours; inference on a chip takes under a second.
5. **Usability:** output a georeferenced flood mask viewable on a map.

### Initial architecture and design plans
- **Baselines:** Otsu thresholding on VV/VH backscatter [3, 4]; U-Net [5] with a ResNet-34 encoder (ImageNet-pretrained and from scratch).
- **Foundation model:** Prithvi [6] (100M or EO-2.0 [7]) with a segmentation decoder, fine-tuned on:
  1. Optical only (reproduce the published setting as a sanity check),
  2. **SAR only**, mapping the 2 radar channels into the model's input via a learned 1×1 convolution "adapter" vs. channel duplication/zero-filling,
  3. SAR + optical (fusion).
- **Training extras:** weak labels as additional training data; augmentations (flips, rotations, speckle-noise injection); Dice + cross-entropy loss for class imbalance.
- **Demo:** Streamlit + Leaflet/folium map — choose a test chip, view radar image, predicted flood mask and ground truth side by side.

### Step-by-step plan and measures of success
| Stage | Dates | Work | Measure of success |
|---|---|---|---|
| 1. Data | Nov 14–17 | Download Sen1Floods11; data loaders; normalization of SAR (dB scaling) | All splits load; band statistics and sample visualizations |
| 2. Baselines | Nov 17–21 | Otsu thresholding; U-Net on SAR and on SAR+optical | IoU numbers comparable to those reported in [8] |
| 3. Foundation model | Nov 21–28 | Fine-tune Prithvi on optical (sanity check), then SAR-only with each input-adapter strategy, then fusion | SAR-only Prithvi matches or beats SAR-only U-Net on test and/or Bolivia; if not, analyze why (valid negative result) |
| 4. Weak labels and robustness | Nov 28–Dec 2 | Add weakly labeled chips; test speckle noise robustness; analyze failure regions (urban, vegetation) | Documented effect of weak labels; error maps for poster |
| 5. Demo | Nov 30–Dec 5 | Interactive map viewer | Demo shows prediction vs. ground truth for any test chip |
| 6. Poster | Dec 3–8 | Figures and rehearsal | Poster submitted Dec 8 |
| 7. Report | Dec 9–15 | Feedback, IEEE report, GitHub release | Report submitted Dec 15 |

### Team member responsibilities
| Member | Responsibilities |
|---|---|
| **[Member A]** | Data pipeline and SAR preprocessing, Otsu and U-Net baselines, evaluation metrics, weak-label experiments |
| **[Member B]** | Prithvi fine-tuning and input-adapter experiments, fusion model, map demo |
| **Shared** | Literature review, error analysis, poster, report |

*(If working solo, fusion and weak-label experiments become stretch goals; the SAR-only U-Net vs. Prithvi comparison is the core.)*

---

## Feasibility and Limitations

### Endpoint and why we stop there
We stop at **offline evaluation on Sen1Floods11 plus an interactive viewer for its test chips**. We will not build a live pipeline that downloads new Sentinel-1 scenes for current floods, because acquiring and preprocessing raw SAR scenes (calibration, terrain correction) is a substantial engineering project beyond a four-week course timeline.

### Expected challenges and initial solutions
- **Small hand-labeled set (446 chips)** → heavy augmentation, weak-label pretraining, and parameter-efficient fine-tuning of the foundation model.
- **Class imbalance** (most pixels are not water) → Dice/focal loss and water-class IoU as the main metric.
- **Radar speckle noise** → speckle augmentation; optionally a simple Lee filter as preprocessing.
- **Input mismatch between optical-pretrained Prithvi and 2-band SAR** → compare several adapter strategies; if transfer fails, analyze attention/feature maps to explain why.
- **Foundation model memory use** → small batch sizes, mixed precision and gradient checkpointing; fall back to the smaller model.

### Limitations still to investigate
- Whether Prithvi's temporal/multi-frame input format and tooling (e.g., TerraTorch) can be adapted to single-date SAR without major code changes.
- Whether the Bolivia event alone is a reliable measure of geographic generalization (it is a single event).
- Label quality: hand labels were drawn mainly from optical imagery, so some water visible in radar but not optical (or vice versa) may be mislabeled.
- Whether results hold for flooded urban areas and flooded vegetation, which are known hard cases for SAR and are under-represented in the dataset.

---

## Potential Impact
- **Disaster response:** faster, cloud-independent flood maps can guide evacuation, rescue and aid in the critical first days.
- **Climate adaptation and insurance:** better historical flood maps improve risk models for infrastructure planning and insurance.
- **Remote sensing more broadly:** evidence on whether optical-pretrained foundation models transfer to radar informs other SAR tasks — oil-spill detection, sea-ice mapping, deforestation monitoring and ship detection.
- **Foundation model research:** a concrete study of cross-modal transfer helps decide whether separate radar foundation models are needed.

---

## References
[1] B. Tellman *et al.*, "Satellite imaging reveals increased proportion of population exposed to floods," *Nature*, vol. 596, pp. 80–86, 2021.

[2] R. Torres *et al.*, "GMES Sentinel-1 mission," *Remote Sensing of Environment*, vol. 120, pp. 9–24, 2012.

[3] N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979.

[4] S. Martinis, A. Twele, and S. Voigt, "Towards operational near real-time flood detection using a split-based automatic thresholding procedure on high resolution TerraSAR-X data," *Natural Hazards and Earth System Sciences*, vol. 9, pp. 303–314, 2009.

[5] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Proc. MICCAI*, 2015.

[6] J. Jakubik *et al.*, "Foundation models for generalist geospatial artificial intelligence," arXiv:2310.18660, 2023.

[7] D. Szwarcman *et al.*, "Prithvi-EO-2.0: A versatile multi-temporal foundation model for Earth observation applications," arXiv:2412.02732, 2024.

[8] D. Bonafilia, B. Tellman, T. Anderson, and E. Issenberg, "Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1," in *Proc. IEEE/CVF CVPR Workshops*, 2020.

[9] G. Konapala, S. V. Kumar, and S. K. Ahmad, "Exploring Sentinel-1 and Sentinel-2 diversity for flood inundation mapping using deep learning," *ISPRS Journal of Photogrammetry and Remote Sensing*, vol. 180, pp. 163–173, 2021.

[10] G. Mateo-Garcia *et al.*, "Towards global flood mapping onboard low cost satellites with machine learning," *Scientific Reports*, vol. 11, 7249, 2021.
