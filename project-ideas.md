# ELEC 576 Project Ideas

## Profile (from interview)
- **Interests:** vision + science/health, any area with ample public data
- **Skills:** intermediate (have trained CNNs/transformers, can fine-tune)
- **Compute:** one good GPU
- **Team:** solo or 2, no domain expert or private data
- **Style:** novel application + a tool/demo

**Rubric constraints** (see [project-rubric.md](project-rubric.md)): poster due **Dec 8**, report due **Dec 15**. Background/Motivation is the biggest poster section (30 pts) and rewards a clear literature gap and a novel application. The report needs ≥3 figures, documented failed experiments, and code on GitHub.

Each idea uses public data, trains on one GPU in hours, and has a "baseline → our method" story plus a Gradio/Streamlit demo.

---

## 1. Skin-lesion triage that works across skin tones ⭐ recommended
- **Problem:** Dermatology classifiers trained mostly on light skin perform worse on darker skin, a well-documented gap.
- **Data:** ISIC 2019/2020 (train); Fitzpatrick17k and DDI (Diverse Dermatology Images) for evaluation by skin tone.
  - *Access note:* DDI requires agreeing to a data-use form through Stanford AIMI. It's free but not instant, so request it on day 1. Fitzpatrick17k is downloaded from image URLs in its CSV, and some links may be dead.
- **Method:** Fine-tune a ViT/DINOv2 baseline → measure the accuracy gap by Fitzpatrick type → try fixes: skin-tone color augmentation, reweighting, diffusion-generated darker-skin samples.
- **Demo:** Upload a photo → risk score + Grad-CAM heatmap + a warning when the image is out of distribution.
- **Why it scores well:** clear societal motivation, a measurable gap, informative failed fixes, and strong figures (gap-by-skin-type bar chart, heatmaps).

## 2. Camera-trap wildlife ID at new camera sites
- **Problem:** Species classifiers break when deployed at new camera locations because of different lighting and backgrounds.
- **Data:** iWildCam from the WILDS benchmark, with official splits by location (`pip install wilds`).
- **Method:** CLIP/DINOv2 linear probe vs. full fine-tune vs. few-shot adaptation using 10–50 labeled images from each new site.
- **Demo:** Drop in a folder of trap images → species counts + empty-frame filtering.
- **Gap:** label-efficient adaptation per site is less studied than full-benchmark accuracy.

## 3. Flood mapping from satellite radar
- **Problem:** Clouds block optical imagery during floods. Radar (SAR) sees through clouds but is hard to interpret.
- **Data:** Sen1Floods11 (Sentinel-1 SAR + Sentinel-2 + hand labels).
- **Method:** U-Net baseline → fine-tune a geospatial foundation model (e.g., Prithvi) → compare SAR-only vs. SAR+optical fusion and test generalization to unseen countries.
- **Demo:** Interactive map showing predicted flood extent for a chosen tile.

## 4. Calorie estimation from a single food photo
- **Problem:** Nutrition tracking is tedious, and estimating portion size is the hard part.
- **Data:** Nutrition5k (dish images with depth + measured calories/macros).
- **Method:** Regress calories from RGB → add predicted depth from a monocular depth model → compare with zero-shot VLM estimates.
- **Demo:** Phone-style upload → estimated calories and macros.
- **Novel angle:** whether off-the-shelf monocular depth recovers most of the benefit of real depth sensors.

## 5. Diabetic retinopathy screening on low-quality images
- **Problem:** Screening in low-resource settings uses cheap or smartphone cameras that produce blur and glare.
- **Data:** APTOS 2019 + EyePACS (Kaggle); Messidor-2 for cross-dataset testing (requires a request form).
- **Method:** Fine-tune a baseline → degrade test images with blur/noise/glare → add robustness training and quality-aware rejection ("retake photo").
- **Demo:** Upload a fundus image → grade + image-quality check.

---

## Recommendation
**Idea 1** fits best: a ready-made gap and novelty story, clean public data, modest compute, and a compelling demo. **Idea 2** is the safest technically if you'd rather avoid medical data and data-access forms.

## Timeline for Idea 1 (Nov 14 → Dec 15)

| Dates | Milestone |
|---|---|
| Nov 14–16 | Request DDI access; download ISIC + Fitzpatrick17k; set up GitHub repo |
| Nov 17–21 | Baseline: fine-tune ViT/DINOv2 on ISIC; evaluate per Fitzpatrick type; first gap figure |
| Nov 22–28 | Fixes: color augmentation, reweighting; log every run (including failures) |
| Nov 29–Dec 2 | Diffusion-augmented samples (stretch goal); Gradio demo with Grad-CAM. **Dec 2: availability form** |
| Dec 3–7 | Make the poster: abstract, motivation figure, method figure, results figure; rehearse the 5-minute talk |
| **Dec 8, 5 pm** | **Poster submitted to Canvas + Gathertown** |
| **Dec 9** | **Poster presentation** |
| Dec 10–15 | Address feedback, write the IEEE report (4–6 pages, ≥3 figures, code link, member roles). **Dec 15: submit** |

## Verification before committing
- Confirm each dataset downloads (and DDI access is granted) in the first few days.
- Run a 1-hour baseline on a subset in week 1 to confirm training fits on your GPU.
