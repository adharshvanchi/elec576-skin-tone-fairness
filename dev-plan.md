# Dev Plan — Closing the Skin-Tone Gap in AI Skin-Lesion Triage

**Owner:** Ramadharsh Vanchinathan (solo) · **Course:** ELEC 576 · **Plan written:** Nov 18, 2026 · **Updated:** Nov 24, 2026 (charter + bucket plan)

- Submission proposal: [proposals/proposal-1-skin-tone-dermatology.md](proposals/proposal-1-skin-tone-dermatology.md) ([PDF](proposals/proposal-1-skin-tone-dermatology.pdf))
- Course rubric: [project-rubric.md](project-rubric.md)

---

## 0. Project charter

| Item | Decision |
|---|---|
| Primary goal | **Maximize course grade**: optimize for the poster and report rubrics |
| Core question the results answer | **Which low-cost mitigation should be used to shrink the skin-tone gap?** |
| Audience for conclusions | Clinicians and health-equity researchers (plain-language framing) |
| Winner metric | Smallest **absolute FST I–II vs. V–VI ROC-AUC gap on DDI**, with overall ROC-AUC dropping ≤ 2 points vs. baseline |
| Mitigations compared (all core) | Skin-tone color augmentation, balanced sampling, Group DRO |
| Training data | **Fitzpatrick17k-C** (cleaned version) |
| External test | DDI only (arrived Dec 6) |
| Demo | **Minimal**: upload → prediction + heatmap, built only after results |

### Drift check (asked at every checkpoint)
1. Does this bucket's output help answer "which fix to use", judged by the DDI gap metric?
2. Does it produce a figure or a section that the poster or report rubric grades?
3. Did any confirmed decision change? If so, record it in the decision log with the reason.

### How we work
- Work proceeds in **buckets** (§6). Each bucket starts with a short plan for approval and ends at a **checkpoint** where you review:
  - the code and a summary
  - results and figures
  - updates to the decision log
- **Since Dec 1:** the Windows/WSL desktop owns the project. Claude Code runs there, in the repo cloned inside WSL, so it can run code on the RTX 4060 directly; you reach the session from the Mac or phone via Remote Control. The Mac copy is a read-only backup.
- Nothing is committed automatically.

---

## 1. Project summary (from the proposal)

**Problem.** Skin-lesion classifiers are trained mostly on light skin and are less accurate on darker skin. The goal is a model that flags malignant lesions **equally well across Fitzpatrick skin types (FST I–VI)**.

**Gap.** The disparity is well documented [Groh 2021, Daneshjou 2022], but there is no reproducible comparison of *low-cost* mitigations (skin-tone color augmentation, group-balanced sampling, Group DRO) on *modern pretrained backbones* (e.g., DINOv2), validated on an *external, biopsy-confirmed, skin-tone-balanced* test set (DDI).

**Approach.**
1. Train on **Fitzpatrick17k-C**; test externally on **DDI** (never used for training or model selection).
2. Measure the per-FST performance gap for a baseline.
3. Compare mitigations: color augmentation, balanced sampling, Group DRO. Diffusion-generated darker-skin images are a **stretch goal**.
4. Build a **minimal Streamlit** demo: upload → prediction + Grad-CAM heatmap.

**Design requirements.**
| # | Requirement | How it's measured |
|---|---|---|
| R1 | Accuracy ≥ baseline | Balanced accuracy, ROC-AUC (malignant vs. not) |
| R2 | Smaller fairness gap | ROC-AUC gap, FST I–II vs. V–VI, on DDI (primary) and F17k-C test |
| R3 | External validity | Gains must hold on DDI |
| R4 | Interpretability | Grad-CAM or attention maps |
| R5 | Safety | OOD warning (stretch; the minimal demo shows prediction + heatmap only) |
| R6 | Feasibility | Each run fits in 8 GB VRAM and finishes in a few hours |

**Success criterion.** The winner is the mitigation with the smallest FST I–II vs. V–VI ROC-AUC gap on DDI whose overall ROC-AUC drops ≤ 2 points vs. baseline. If none qualifies, report it as a negative result with analysis.

**Out of scope.** Clinical validation, prospective data, dermatologist review.

---

## 2. Decision log

### Confirmed
| Date | Decision | Reason / source |
|---|---|---|
| Nov 18 | Solo project | Interview |
| Nov 18 | Compute: local RTX 4060 (8 GB), Windows + WSL2, Python `venv` + `pip` | Interview |
| Nov 18 | Tracking: TensorBoard + CSV logs | Interview |
| Nov 18 | Demo framework: Streamlit | Interview |
| Nov 18 | Code: private GitHub repo → **public before Dec 15** | Interview; report requires the link |
| Nov 18 | Diffusion augmentation is a stretch goal | Interview |
| Nov 24 | Primary goal: maximize course grade | Charter interview |
| Nov 24 | Core question: which low-cost mitigation to use | Charter interview |
| Nov 24 | Audience: clinicians / health equity | Charter interview |
| Nov 24 | Winner metric: DDI FST I–II vs. V–VI ROC-AUC gap, overall AUC drop ≤ 2 points | Charter interview |
| Nov 24 | All three mitigations stay core (color aug, balanced sampling, Group DRO) | Charter interview |
| Nov 24 | Train on Fitzpatrick17k-C (cleaned) | Charter interview; avoids known duplicates and label errors |
| Nov 24 | Interim external test: held-out F17k-C subset until DDI arrives | Charter interview |
| Nov 24 | Demo reduced to minimal (prediction + heatmap), built after results | Charter interview; demo is not graded |
| Nov 24 | Workflow: write on Mac → push → run on WSL → share outputs | Charter interview |
| Nov 24 | Checkpoints show code + summary, results/figures, decision-log updates; no automatic commits | Charter interview |
| Nov 24 | Repo: whole `elec-576-project/` folder, named `elec576-skin-tone-fairness` | B1 planning |
| Nov 24 | Python 3.12 (WSL Ubuntu 24.04); code supports 3.10+ | B1 planning |
| Nov 24 | `project-rubric.md` kept out of git (contains the Gathertown password; repo goes public Dec 15) | B1 planning |
| Nov 24 | PyTorch installed from pytorch.org (CUDA build); exact versions recorded in `requirements-lock.txt` from the WSL install | B1 planning |
| Dec 1 | **Workflow changed:** the Windows/WSL desktop (RTX 4060) now owns the project. The GitHub repo cloned on WSL is the source of truth; Claude Code runs on the desktop and is reached from the Mac or phone via Remote Control. The Mac copy is a read-only backup. Replaces the Nov 24 "write on Mac → push → run on WSL" workflow. | User decision |
| Dec 1 | **Corrects Nov 24:** the desktop runs **Ubuntu 22.04 with Python 3.10.12**, not 24.04 / 3.12. Kept as is (code supports 3.10+; upgrading would cost time and risk the ROS setup on this machine) | B1 run on the desktop |
| Dec 1 | ROS 2 Humble, sourced in `~/.bashrc`, sets `PYTHONPATH`; the project venv's `activate` script unsets it so ROS packages don't leak into the project or the lock file | B1 run on the desktop |
| Dec 1 | **B1 closed.** torch 2.14.1+cu130 sees the RTX 4060. Batch 32, fp16 autocast, 224 px: ResNet-50 326 img/s, 1.8 GB peak; DINOv2 ViT-S/14 329 img/s, 1.95 GB; ViT-B/14 113 img/s, 4.4 GB, so ViT-B is a viable B3 candidate. Versions pinned in `requirements-lock.txt` | `results/env_check.json` |
| Dec 1 | **Compressed schedule:** B2 Dec 1–2, B3 Dec 2–3, B4 Dec 4–5, B5 (Grad-CAM figure) Dec 6, B6 Dec 6–8, B7 Dec 9–15; demo moved after the poster or cut | User approval; schedule slipped ~1 week |
| Dec 1 | **Training label: 3-way** (non-neoplastic / benign / malignant) on all F17k-C images; score = P(malignant). Primary metric malignant vs. benign (matches DDI's biopsied tumors); malignant vs. rest secondary | User decision; keeps all data while matching DDI's task |
| Dec 1 | **Interim external test: F17k-C's second source website.** Train/val/test on the first site's (DermaAmin) images; the second site's images held out as a stand-in until DDI arrived. Replaces "held-out F17k-C subset" (Nov 24). Superseded Dec 6: the second site's images are not used at all | User decision |
| Dec 1 | Drop the 296 F17k-C images with unknown FST | Fairness metrics and Group DRO need a skin type per image (2.6% of data) |
| Dec 1 | Images from the F17k-C authors' renamed archive (Zenodo 11101338, `Fitzpatrick17k_CategorizedAbbrvs.zip`), downloaded by the user in a browser: sampled DermaAmin URLs (79% of images) all 404, and Zenodo blocks this machine with a 403 | B2 data check; user decision |
| Dec 2 | Splits keep F17k-C's own train/val/test partition for DermaAmin images (its duplicate-aware split) → train 6,119 / val 885 / internal test 1,736. Also dropped 33 images with no source URL (site unknown) | B2 build |
| Dec 2 | B3/B4 training: **full fine-tune** (lower LR for backbone than head) | User decision; mitigations act on the whole model |
| Dec 2 | **3 seeds** per configuration (baselines and mitigations); report mean ± spread plus bootstrap CIs | User decision; separates real gap changes from training noise |
| Dec 2 | Backbones compared in B3: ResNet-50 (E0), DINOv2 ViT-S/14 (E1), **ViT-B/14 (E1b, added)** | User decision; ViT-B fits (4.4 GB) and adds a scale-vs-fairness point |
| Dec 2 | Checkpoint selection: **overall val ROC-AUC, malignant vs. benign** (no per-group selection) | User decision; matches the DDI task; val has only 16 FST V–VI tumors |
| Dec 2 | Baselines use plain cross-entropy (no class weights); rebalancing is left to B4 mitigations | B3 plan, approved with the plan |
| Dec 2 | **B3 closed. Backbone for B4: DINOv2 ViT-S/14.** Baselines (3 seeds, malignant vs. benign val AUC): ResNet-50 0.821; ViT-S 0.876; ViT-B 0.890 | User decision; ViT-S is within noise of ViT-B on val, steadier across seeds and 2.6× faster (ViT-B overfits fast) |
| Dec 2 | **Baselines show no significant skin-tone gap** on the test sets then available (all gap CIs include 0). Framing: run B4 as planned and **add an evaluation-only case-mix analysis** (equalize diagnosis mix across FST groups) to test whether the null holds | User decision; honest null result plus a novel, cheap analysis |
| Dec 2 | **Winner rule clarified: smallest absolute gap** \|AUC(I–II) − AUC(V–VI)\| (signed value reported alongside), overall AUC drop ≤ 2 points | User decision; rewards equal performance, not over-favoring either group |
| Dec 2 | E2 color augmentation = **skin-tone shift in CIELAB**: shift L* and b* toward a randomly drawn Individual Typology Angle (ITA), applied to 50% of training images | User decision; targets skin tone specifically (cf. Kinyanjui et al. 2020) |
| Dec 2 | E3 balanced sampling and E4 Group DRO use **9 groups = FST group × label** (Group DRO step size 0.01, not tuned) | User decision; protects rare cells such as dark-skin malignant (53 training images); report notes the class-rebalancing confound |
| Dec 2 | Case-mix analysis method: **direct standardization**: restrict to tumor diagnoses present in both FST I–II and V–VI; weight FST I–II images so their diagnosis mix matches V–VI (V–VI unweighted); weighted ROC-AUC, same bootstrap | B4 build; reweighting the small V–VI group would be too noisy. Caveat: the weighted I–II group's effective sample size is much smaller than its raw count |
| Dec 2 | B4 runs complete (E2–E4 × 3 seeds); before DDI, all three fixes kept overall AUC within 0.5 pts of E1 but none narrowed \|gap\|. Winner rule clarified below | B4 checkpoint |
| Dec 2 | `b4_report.py` states the direction of the \|gap\| change explicitly and writes one winner table per test split, after the first draft called a widened gap a "reduction" and overwrote another split's table | Reporting bug found while reviewing B4 output |
| Dec 2 | Winner rule: a fix wins only if it is eligible (AUC drop ≤ 2 pts) **and** its \|gap\| is smaller than the baseline's; otherwise **no winner** (negative result) | User decision at B4 checkpoint (option a) |
| Dec 2 | E5 (combined fixes) cut: no single fix narrowed the gap, so a combination has nothing to build on; time goes to B5 | User decision at B4 checkpoint; cut order |
| Dec 2 | B5 heatmaps: Grad-CAM (ref [12]) for the malignant logit on the last ViT block's 16×16 patch tokens, implemented with PyTorch hooks (no new dependency) | User decision at B5 planning |
| Dec 2 | B5 explains the E1 baseline, seed 0 only | User decision; one model keeps the poster panel simple |
| Dec 2 | B5 examples chosen by script: malignant tumors, FST I–II vs. V–VI × correct/incorrect, 2 each (8 images). Correct = argmax is malignant (no threshold tuning); most confident = highest P(malignant) if correct, lowest if incorrect. Images from the internal F17k-C test since Dec 6 | User decision (fixed rule, no cherry-picking); argmax matches the B3 balanced-accuracy convention |
| Dec 2 | Figure 4 keeps whatever images the selection rule picks, including ones that suggest label noise (no hand-editing of the selection) | User decision at B5 checkpoint (option a) |
| Dec 2 | B5 adds a quantitative Grad-CAM check: share of heatmap mass in the central half-area square, malignant tumors, FST I–II vs. V–VI, E1 seed 0. Computed on DDI since Dec 6 (numbers only): correct calls more centered than misses; no difference by skin type | User decision at B5 checkpoint |
| Dec 2 | Poster: LaTeX (tikzposter), landscape 48×36 in, plain clean design (white, figure blue accent, no logos) | User decision at B6 planning |
| Dec 2 | Figure 2 (pipeline diagram) drawn in matplotlib in the same style as Figures 1, 3, 4 | User decision at B6 planning |
| Dec 3 | Poster compiled with Tectonic 0.17 (single-binary LaTeX engine in `~/.local/bin`, no sudo); tikzposter's usable width recomputed after `\geometry` for 48×36 in | User approval; no TeX was installed |
| Dec 3 | Poster uses poster-sized figure versions (`--poster` on each figure script → `*_poster.{png,pdf}`): larger text (about 14–22 pt in print, was 8–9), shorter labels, in-figure titles/footnotes moved into the LaTeX captions; report versions unchanged (byte-identical). References set in `\scriptsize` to fit | User approved the figure pass Dec 3 |
| Dec 3 | Repo stays private until the user explicitly asks to make it public (overrides the Nov 18 "public before Dec 15" plan as a timing rule; the report still needs the link) | User instruction |
| Dec 3 | B6 closed; poster content reviewed by the user during the final review before the Dec 8 submission | User decision |
| Dec 3 | B7 report in LaTeX IEEEtran (conference), built with Tectonic; source in `report/` | User decision at B7 planning |
| Dec 3 | Group Member Roles: solo author; disclose Claude Code as a coding/writing assistant under the author's direction (user to check the course AI policy) | User decision at B7 planning |
| Dec 3 | Report depth from existing results only (no new training): hyperparameters, per-seed and internal-test tables, case-mix-adjusted gaps, center-share table, ITA check, bugs found and fixed | User decision at B7 planning |
| Dec 3 | Draft the full report now; revise after the Dec 9 poster feedback (and DDI if access arrives) | User decision at B7 planning |
| Dec 3 | Report figures: Figs. 1 and 4 get short, wide `--report` layouts (`*_report.{png,pdf}`) so the report fits 6 pages; Figs. 2 and 3 reuse the poster versions. Default and poster versions unchanged | Page limit (first draft ran to 7 pages of body) |
| Dec 6 | **DDI arrived** (user download, 656 images; metadata matches the paper). All 18 trained runs scored on DDI with their existing checkpoints (no training, tuning or selection on DDI); per-image DDI predictions kept in gitignored `results/preds_ddi/`, only aggregate metrics committed | Charter: DDI is the primary external test; no-redistribution agreement |
| Dec 6 | Winner rule applied on DDI (primary, per the charter) | Charter (Nov 24): winner metric is the DDI gap |
| Dec 6 | **Project data = F17k-C and DDI only.** Models are kept as trained (DermaAmin images only, no retraining); the methods section says F17k-C's other source website is not used. DDI is the only external test | User decision during the B2 re-check (chose this over retraining) |
| Dec 6 | **Remove the second source website's images from the project altogether**: no split file, predictions, metrics, figures or text use them. Internal F17k-C test and DDI are the only test sets | User decision after the B2 re-check |
| Dec 6 | Report/poster describe training data as "F17k-C images from one of its two source websites (DermaAmin); the other site's images are not used" | User decision |
| Dec 6 | Keep pretraining-data names (ImageNet, LVD-142M) and the cited F17k-C paper title: they describe model weights and a citation, not project data | User decision |
| Dec 6 | Delete the unused project-idea documents; remove other datasets from dev-plan.md; keep the submitted proposal-1 unchanged | User decision |
| Dec 6 | Figure 4 redone on internal-test malignant tumors (F17k, CC BY-NC-SA); Grad-CAM center share computed on DDI as numbers only | User decision (DDI images cannot be redistributed) |
| Dec 6 | Internal-test near-duplicates of training images (2 confirmed by eye, up to ~7 tumors, none FST V–VI): keep as is, mention as a limitation in the report | User decision after the B2 re-check |
| Dec 6 | **E3 on DDI is a tie, not a winner** (\|gap\| 0.0536 vs. 0.0540). A fix must narrow \|gap\| by at least 0.001, the reported precision; otherwise it's a tie. Result: **no winner** on DDI | User decision (followed recommendation) |
| Dec 6 | Report and talk script mention that the baseline calls only 41 of 171 DDI malignancies malignant at its top label (AUC hides thresholds); poster unchanged for space | User decision at B5 re-check |
| Dec 6 | Poster adds a "New here" Results bullet and a "What drove the results" Conclusion bullet to meet the rubric's novelty and methods-influence items | User approval at B6 re-check |
| Dec 6 | **Report page rule: 6 pages of non-reference content**; references may run onto page 7 | User decision at B7 re-check |
| Dec 6 | **Per-diagnosis breakdown of the DDI gap done for the report** (the poster promised it): each cancer family vs. all benign tumors of the same skin group, and the gap without mycosis fungoides, for every method (`scripts/ddi_by_diagnosis.py`, evaluation only) | User decision at B7 re-check |
| Dec 6 | Report Results opens with a novelty sentence mirroring the poster's "New here" bullet | User decision at B7 re-check |
| Dec 9 | Report Table V: malignant diagnosis mix by skin group, F17k-C training vs. DDI (`scripts/disease_distribution.py` → `results/disease_distribution.md`). Mycosis fungoides = 5 of 53 dark-skin training malignancies vs. 26 of 48 (54%) of DDI's. Fig. 4 shrunk to 0.70\textwidth and repeated sentences trimmed to keep 6 pages of content | User request: support the under-represented rash-like-cancer argument |
| Dec 9 | Cite concurrent FAIMI 2026 workshop paper "When Fairness Transfer Backfires" (anonymous, OpenReview yYhsCQx7Ro) in prior work, Results novelty, Discussion and Future directions as corroboration only (reviewers questioned its rigor; small samples). Novelty reworded: pre-specified, three-seed, fine-tuned, includes recoloring. Methods trimmed and Fig. 3 at 0.60\textwidth to keep 6 pages | User request |
| Dec 1 | `project-rubric.md` stays in the local WSL folder (needed for review and rubric checks) but is gitignored and untracked | User decision; it had been committed by mistake and contains the Gathertown password |

### Still open
| Decision | Options | Decide at | Input needed |
|---|---|---|---|
| Diffusion model (stretch) | e.g., Stable Diffusion 1.5 / SDXL-Turbo | Only if starting the stretch | Fits in 8 GB? |

### Status (Dec 1)
- [x] DDI access requested; downloaded Dec 6
- [x] B0 charter approved (Nov 24)
- [x] B1: repo files written (Nov 24); env check passed on the RTX 4060 (Dec 1)
- [x] Environment set up (Dec 1)
- [x] F17k-C images downloaded and verified (Dec 2): all split images present and readable (8,740 used since Dec 6)
- [x] B2 checkpoint (Dec 2)

---

## 3. Data

| Dataset | Use | Link | Access | Notes |
|---|---|---|---|---|
| **Fitzpatrick17k-C** (cleaned) | **Train / val / internal test (default)** | [Zenodo record](https://zenodo.org/records/12739457) · [critique.kabhishe.com](https://critique.kabhishe.com/) | Public (metadata CC BY 4.0) | Duplicates and erroneous images removed; standardized splits. Images come from the original F17k sources. |
| **Fitzpatrick17k** (original) | Image source for F17k-C | [github.com/mattgroh/fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) | Public CSV (`fitzpatrick17k.csv`); images from the URL column, or the full set from the authors on request via a form in the repo | 16,577 images, 114 conditions, FST I–VI. Some source URLs may be dead. |
| **DDI** | **External test only** | [Stanford AIMI DDI page](https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images) · [project site](https://ddi-dataset.github.io) | Register on AIMI portal, accept non-commercial research-use agreement. **Do not share the download link.** Must acknowledge Stanford AIMI. | 656 images, 570 patients: 208 FST I–II, 241 III–IV, 207 V–VI. Biopsy-confirmed. **Access requested.** |

**Data rules**
- DDI is never used for training, tuning, threshold selection or early stopping.
- Only F17k-C images from one of its two source websites (DermaAmin) are used; the other site's images are not used. DDI is the only external test and is never used for training or tuning.
- F17k-C images with unknown FST (`fst` = 0, 296 images) are dropped.
- Stratify splits by FST and diagnosis; fix seeds; commit split CSVs (not images) to the repo.
- Keep raw images out of git (`data/` in `.gitignore`).

---

## 4. Papers

| Ref | Paper | Link | Why it matters |
|---|---|---|---|
| [1] | Esteva et al., *Nature* 2017 — dermatologist-level skin cancer classification | [doi:10.1038/nature21056](https://doi.org/10.1038/nature21056) | Background: DL in dermatology |
| [5] | Adamson & Smith, *JAMA Dermatology* 2018 — ML and disparities in dermatology | [doi:10.1001/jamadermatol.2018.2348](https://doi.org/10.1001/jamadermatol.2018.2348) | Motivation |
| [6] | Groh et al., CVPRW 2021 — Fitzpatrick17k | [arXiv:2104.09957](https://arxiv.org/abs/2104.09957) | Training dataset; prior gap results |
| [7] | Daneshjou et al., *Science Advances* 2022 — DDI | [doi:10.1126/sciadv.abq6147](https://doi.org/10.1126/sciadv.abq6147) · [PMC9374341](https://pmc.ncbi.nlm.nih.gov/articles/PMC9374341/) | External test set; 27–36% ROC-AUC drop |
| [8] | Kinyanjui et al., MICCAI 2020 — fairness across skin tones | [doi:10.1007/978-3-030-59725-2_31](https://doi.org/10.1007/978-3-030-59725-2_31) | ITA skin-tone proxy (useful for color augmentation) |
| [9] | Ktena et al., *Nature Medicine* 2024 — generative models improve fairness | [doi:10.1038/s41591-024-02838-6](https://doi.org/10.1038/s41591-024-02838-6) | Closest prior work for the diffusion stretch goal |
| [10] | Sagawa et al., ICLR 2020 — Group DRO | [arXiv:1911.08731](https://arxiv.org/abs/1911.08731) | Mitigation method |
| [11] | Oquab et al., TMLR 2024 — DINOv2 | [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) · [code](https://github.com/facebookresearch/dinov2) | Candidate backbone |
| [12] | Selvaraju et al., ICCV 2017 — Grad-CAM | [arXiv:1610.02391](https://arxiv.org/abs/1610.02391) | Interpretability |
| [13] | Rombach et al., CVPR 2022 — latent diffusion | [arXiv:2112.10752](https://arxiv.org/abs/2112.10752) | Diffusion stretch goal |
| [14] | Abhishek, Jain & Hamarneh, 2024 — quality of Fitzpatrick17k | [arXiv:2401.14497](https://arxiv.org/abs/2401.14497) | Duplicates/label errors; F17k-C |

Re-check author lists and page numbers in Google Scholar before the final report.

---

## 5. Environment setup (WSL2 + venv)

1. On Windows: install the latest NVIDIA Game Ready/Studio driver (it provides CUDA to WSL2). Do **not** install a separate Linux NVIDIA driver inside WSL.
2. In WSL2 (Ubuntu): confirm `nvidia-smi` shows the RTX 4060.
3. Keep the repo and data **inside the WSL filesystem** (e.g., `~/projects/...`), not under `/mnt/c`, for much faster image loading.
4. Create the environment:
   ```bash
   python3 -m venv .venv
   ```
   ```bash
   source .venv/bin/activate
   ```
   Then install PyTorch with CUDA using the command generated at [pytorch.org/get-started](https://pytorch.org/get-started/locally/), followed by project packages. Versions are pinned in `requirements.txt` (written in B1).
5. Smoke test: `python -c "import torch; print(torch.cuda.is_available())"` prints `True`.

**8 GB VRAM tactics:** mixed precision (`torch.autocast`), batch size 16–32 with gradient accumulation, 224×224 inputs, ViT-S before ViT-B, cache frozen-backbone features for quick linear-probe runs.

### Suggested repo layout (finalized in B1)
```
skin-tone-fairness/
├── data/                # gitignored: raw images, DDI
├── splits/              # committed CSVs: train/val/test with FST + label
├── src/
│   ├── data/            # download, verify, dataset classes, transforms
│   ├── models/          # backbone + head builders
│   ├── train.py         # one entry point, config-driven
│   └── evaluate.py      # per-FST metrics, gap, bootstrap CIs
├── configs/             # one YAML per experiment
├── runs/                # gitignored: TensorBoard logs, checkpoints
├── results/             # committed CSV summaries + figures
├── demo/app.py          # minimal Streamlit app
└── README.md
```

---

## 6. Buckets

Each bucket starts with a short plan for approval and ends at a checkpoint where you review the output and answer the drift check before we move on.

| # | Bucket | Target dates | Output | Decision verified at checkpoint |
|---|---|---|---|---|
| B0 | Charter + decision log | Nov 24 ✅ | This document updated with charter, decision log and bucket list | Charter wording |
| B1 | Repo skeleton + environment | Dec 1 ✅ | Repo layout, `requirements.txt`, `.gitignore`, GPU smoke-test script, README setup steps | Environment works on WSL (your run output); repo name |
| B2 | Data pipeline | **Dec 1–2** | F17k-C download/verify script, label mapping, split CSVs, split-statistics table, DDI loader | **Training label**; split sizes per FST group |
| B3 | Training + evaluation harness + baselines | **Dec 2–3** | `train.py`, `evaluate.py` (per-FST ROC-AUC, gap, bootstrap CIs), ResNet-50 vs. DINOv2 ViT-S runs, **Figure: baseline gap** | **Backbone**; baseline gap is measurable |
| B4 | Mitigations + ablation | **Dec 4–5** | Color aug, balanced sampling, Group DRO; ablation table; **Figure: gap by method**; failed-run log | **Winning fix** by the DDI gap metric |
| B5 | Explanations (+ demo after poster, or cut) | **Dec 6** | Grad-CAM figure (light vs. dark skin); minimal Streamlit page only after the poster | Demo stays minimal |
| B6 | Poster | **Dec 6–8** (closed Dec 3) | Poster sections mapped to the rubric, 5-minute script | Rubric coverage |
| B7 | Final report | Dec 9–15 | IEEE report, 4–6 pages, ≥ 3 figures, code availability, member roles; swap in DDI if access arrives | Rubric coverage; repo made public |
| — | Stretch (only if B1–B5 are done) | — | Diffusion-generated darker-skin images; OOD warning | — |

### Course deadlines inside the buckets
- **Dec 2, 11:59 pm** — poster availability form (during B4; you are team captain)
- **Dec 8, 5 pm** — poster to Canvas and Gathertown (end of B6)
- **Dec 9** — poster presentation in Gathertown: 5 min talk + 5 min questions; log in 15 minutes early
- **Dec 15, 11:59 pm** — final report PDF to Canvas (end of B7)

Detailed task lists for each bucket are written in that bucket's plan, not here.

---

## 7. Experiments and figures

### Experiment matrix
| ID | Backbone | Mitigation | Bucket |
|---|---|---|---|
| E0 | ResNet-50 | None | B3 |
| E1 | DINOv2 ViT-S/14 | None | B3 |
| E1b | DINOv2 ViT-B/14 | None | B3 |
| E2 | ViT-S/14 | Color augmentation | B4 |
| E3 | ViT-S/14 | Balanced sampling | B4 |
| E4 | ViT-S/14 | Group DRO | B4 |
| E5 | ViT-S/14 | Best combination of E2–E4 (if time) | B4 |
| S1 | ViT-S/14 | + diffusion images | Stretch |

Each run reports overall balanced accuracy and ROC-AUC, per-FST-group ROC-AUC, the I–II vs. V–VI gap, and bootstrap 95% CIs, on the F17k-C test split and on DDI.

### Planned figures (report needs ≥ 3; poster needs one per graded section)
| Figure | Rubric section | Bucket |
|---|---|---|
| 1. Example images across FST groups + baseline per-group ROC-AUC showing the gap | Background/Motivation | B3 |
| 2. Pipeline diagram: F17k-C → splits → backbone + mitigation → evaluate on DDI | Experimentation/Model | B6 |
| 3. Gap by method (E0–E5) on DDI, with CIs — **answers the core question** | Results | B4 |
| 4. Grad-CAM examples on light and dark skin, correct and incorrect | Results / Discussion | B5 |

---

## 8. Risks and fallbacks

| Risk | Fallback |
|---|---|
| DDI access delayed | Resolved: DDI downloaded Dec 6 |
| Many dead F17k image URLs | Request the full image set from the authors; report final counts |
| Out of memory on 8 GB | Mixed precision, smaller batch + accumulation, ViT-S, cached features |
| No mitigation meets the winner rule | Report as a negative result with analysis (still meets the rubric) |
| Few FST V–VI images → noisy metrics | Bootstrap CIs; avoid over-claiming small differences |
| Running behind | Drop E5 and all stretch goals; the demo is the first thing cut |
| `project-rubric.md` (Gathertown password) was committed in `a1e47c6` and pushed; `.gitignore` was missing from the clone | **Done Dec 1:** `.gitignore` recreated; rubric untracked (local copy kept for review), purged from all history and force-pushed. Optional before going public: ask GitHub Support to garbage-collect the old commits. The Mac backup must be re-cloned, never pushed from |
| Rubric dates disagree (presentation Dec 9 vs. Dec 11/12; poster deadline shown as "2025") | Confirm with course staff; plan around Dec 8 poster / Dec 9 presentation until told otherwise |
| Schedule slip: B1 not closed by Dec 1, poster due Dec 8 | Run the B1 check first thing on the desktop; compress B2–B4 (see CLAUDE.md "Next step"); drop E5, stretch goals and the demo first |

---

## 9. Rubric deliverables checklist

- [ ] Proposal: team name submitted in the course Google Form ([forms.gle/uuRbUffwjwAFYtrs5](https://forms.gle/uuRbUffwjwAFYtrs5))
- [ ] Proposal PDF submitted
- [x] Dec 2 — poster availability form (submitted by Dec 1)
- [ ] Dec 8 — poster on Canvas + Gathertown
- [ ] Dec 9 — poster presentation
- [ ] Dec 15 — final report PDF with public GitHub link
